"""
2단계: LoRA 파인튜닝 (교사 튜닝과 학생 증류에 같이 쓴다).

- 입력: {"messages": [system, user, assistant, ...]} 형식의 jsonl 파일 (여러 개 가능)
- loss는 assistant 응답(JSON) 토큰에만 계산한다. 입력 부분은 학습하지 않는다.
- 프롬프트는 추론 때와 똑같이 모델의 chat template으로 만든다 (Qwen3의 thinking은 끈 상태).
- 시퀀스 수준 증류는 "교사가 만든 응답"을 정답으로 한 교차 엔트로피 학습이므로 이 스크립트 그대로 쓴다.

사용:
  python 02_train_lora.py --model Qwen/Qwen3-14B --data data/seed.jsonl --out runs/teacher
  python 02_train_lora.py --model Qwen/Qwen3-4B --data data/distill.jsonl data/seed.jsonl --out runs/student
"""
import argparse
import json
import os
import random

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_examples(paths, tok, max_len, last_turn_only=False):
    """대화의 assistant 턴마다 (프롬프트, 정답) 예시를 하나씩 만든다. 프롬프트 부분의 label은 -100."""
    end = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token
    examples, dropped = [], 0
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                msgs = json.loads(line)["messages"]
                turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
                for i in (turns[-1:] if last_turn_only else turns):
                    prompt = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
                    t_ids = tok(msgs[i]["content"] + end, add_special_tokens=False)["input_ids"]
                    if len(p_ids) + len(t_ids) > max_len:
                        dropped += 1
                        continue
                    examples.append({"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids})
    return examples, dropped


class ListDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_collator(pad_id):
    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}
    return collate


def load_model(name, load_4bit):
    use_gpu = torch.cuda.is_available()
    kw = {"device_map": {"": 0}} if use_gpu else {}
    dtype = torch.bfloat16 if use_gpu else torch.float32
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    try:                                               # transformers 버전에 따라 인자 이름이 다르다
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kw)
    if load_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--max_steps", type=int, default=-1, help="동작 확인용 (양수면 이 스텝에서 멈춤)")
    ap.add_argument("--load_4bit", action="store_true", help="GPU 메모리가 부족할 때 4비트로 불러와 학습 (QLoRA)")
    ap.add_argument("--last_turn_only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    examples, dropped = build_examples(args.data, tok, args.max_len, args.last_turn_only)
    if not examples:
        raise SystemExit("학습 예시가 없습니다. --data 경로와 --max_len을 확인하세요.")
    lens = sorted(len(e["input_ids"]) for e in examples)
    print(f"학습 예시 {len(examples)}개 (길이 초과로 제외 {dropped}개), 토큰 길이 중앙값 {lens[len(lens)//2]}, 최대 {lens[-1]}")
    random.shuffle(examples)

    model = load_model(args.model, args.load_4bit)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05,
                                             target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    if torch.cuda.is_available():
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    steps_per_epoch = max(1, len(examples) // (args.batch_size * args.grad_accum))
    total = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "_trainer"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(total * 0.05)),
        logging_steps=max(1, min(10, total // 10)),
        save_strategy="no",
        bf16=torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ListDataset(examples), data_collator=make_collator(tok.pad_token_id))
    result = trainer.train()

    model.save_pretrained(args.out)                    # LoRA 어댑터만 저장 (vLLM의 --lora-modules로 바로 서빙 가능)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"base_model": args.model, "data": args.data, "examples": len(examples), "dropped": dropped,
                   "epochs": args.epochs, "lr": args.lr, "r": args.r, "train_loss": result.training_loss}, f, ensure_ascii=False, indent=2)
    print(f"저장 완료: {args.out} (train_loss {result.training_loss:.4f})")


if __name__ == "__main__":
    main()
