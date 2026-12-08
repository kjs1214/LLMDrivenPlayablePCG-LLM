"""
6단계: LoRA 어댑터를 기본 모델에 합쳐 하나의 모델로 저장한다 (12GB PC로 옮겨 그대로 서빙하기 위함).

사용: python 06_merge_lora.py --base Qwen/Qwen3-4B --adapter runs/student --out runs/student_merged
서빙: vllm serve runs/student_merged --served-model-name pcg-student --max-model-len 4096
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    try:
        model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)
    print(f"합친 모델 저장 완료: {args.out}")


if __name__ == "__main__":
    main()
