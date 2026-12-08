"""
3단계: 교사 모델로 증류 데이터 만들기.

pool의 입력마다 교사 모델이 레이아웃을 여러 번 생성하고, 아래 조건을 모두 만족한 응답만 정답으로 채택한다.
  (1) 필수 규칙 위반 없음 (validate)
  (2) 입력을 만들 때 쓴 속성을 반영함 (check_intent)
  (3) 갈림길 개수를 정했다면, 앱의 후처리에서 코드가 그 개수를 실제로 다 놓을 수 있음 (branch_place)
교사의 원본 출력이 그대로 통과하면 "clean", 자동 보정을 거친 뒤에 통과하면 "fixed"로 표시한다.
--focus 속성(기본 shape,size,pacing)을 언급한 입력은 --n_samples_focus번까지 생성한다. 교사가 자주 틀리는 속성이
거절로 데이터에서 빠지는 쏠림을 줄이기 위한 것이다.
채택된 레이아웃 일부에는 수정 요청 예시(현재 JSON + 수정 문장 → 수정된 JSON)를 덧붙인다.

출력: data/distill.jsonl       학생 학습용 (기본 버전: 갈림길 개수까지만)
      data/distill_full.jsonl  학생 학습용 (학습 버전: 교사 응답에 코드로 갈림길 좌표를 붙인 완성본)
      data/distill_stats.json  채택률, 항목별 실패 횟수
      data/distill_rejected.jsonl  거절된 교사 출력과 거절 이유 (입력별)
      data/dpo_pairs.jsonl     같은 입력의 채택 출력(chosen)과 거절 출력(rejected) 쌍. 나중에 DPO에 쓴다

사용: python 03_teacher_generate.py --model teacher --pool data/pool.jsonl
"""
import argparse
import collections
import copy
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import attributes as A
import common as C
import pcg_core as core


def judge(attrs, raw, seed=0):
    """(채택할 레이아웃 또는 None, 종류, 실패 사유 목록)"""
    try:
        errs = core.validate(A.strip_count(raw))
        intent = A.check_intent(attrs, A.strip_count(raw))
    except Exception:
        return None, "broken", ["broken"]
    if not errs and all(intent.values()):
        out = A.fmt_layout(A.strip_count(raw))          # 자릿수를 통일한 뒤에도 규칙을 지켜야 원본 통과로 인정
        if not core.validate(A.strip_count(out)) and all(A.check_intent(attrs, A.strip_count(out)).values()):
            if not A.branches_fit(out, seed):
                return None, "rejected", ["branch_place"]
            return out, "clean", []
    fixed = copy.deepcopy(raw)
    try:
        core.auto_fix(fixed, random.Random(0))          # 결정적인 보정만 적용 (전투 좌우 랜덤 배치는 하지 않음)
        out = A.fmt_layout(fixed)
        errs2 = core.validate(A.strip_count(out))
        intent2 = A.check_intent(attrs, A.strip_count(out))
    except Exception:
        return None, "broken", ["broken"]
    if not errs2 and all(intent2.values()):
        if not A.branches_fit(out, seed):
            return None, "rejected", ["branch_place"]
        return out, "fixed", []
    reasons = [k for k, v in intent2.items() if not v] + (["rule"] if errs2 else [])
    return None, "rejected", reasons


def work(job):
    client, model, item, n_samples, temperature, allow_fixed = job
    msgs = C.layout_messages(item)
    sd = C.item_seed(item["id"])
    best, reasons, bad = None, [], []                  # bad: 거절된 출력 (DPO의 rejected 후보)
    for s in range(n_samples):
        text = None
        try:
            text, _, _ = C.chat(client, model, msgs, C.LAYOUT_FORMAT, temperature=temperature, seed=s)
            layout, kind, why = judge(item["attrs"], json.loads(text), sd)
        except Exception:
            layout, kind, why = None, "broken", ["broken"]
        if kind in ("rejected", "broken") and text:
            bad.append({"output": text, "reasons": why})
        if kind == "clean":
            return item, layout, "clean", [], bad
        if kind == "fixed" and allow_fixed and best is None:
            best = layout
        reasons += why
    return (item, best, "fixed", [], bad) if best is not None else (item, None, "rejected", reasons, bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="vLLM에 등록된 교사 이름 (LoRA 이름 또는 모델 이름)")
    ap.add_argument("--pool", default="data/pool.jsonl")
    ap.add_argument("--out", default="data/distill.jsonl")
    ap.add_argument("--n_samples", type=int, default=2, help="입력 하나당 생성 횟수")
    ap.add_argument("--n_samples_focus", type=int, default=4, help="focus 속성을 언급한 입력의 생성 횟수")
    ap.add_argument("--focus", default="shape,size,pacing", help="교사가 자주 틀리는 속성 (쉼표로 구분, 빈 값이면 끔)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--no_fixed", action="store_true", help="보정을 거친 응답은 버리고 원본 그대로 통과한 것만 채택")
    ap.add_argument("--edit_ratio", type=float, default=0.25, help="채택된 예시 중 수정 요청 예시를 덧붙일 비율")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pool = C.read_jsonl(args.pool)
    if args.limit:
        pool = pool[:args.limit]
    client = C.make_client(args.base_url)
    focus = {f.strip() for f in args.focus.split(",") if f.strip()}
    is_focus = lambda it: bool(focus & set(it["attrs"].get("mention", [])))
    jobs = [(client, args.model, it, args.n_samples_focus if is_focus(it) else args.n_samples, args.temperature, not args.no_fixed)
            for it in pool]

    rows, rows_full, kinds, fails = [], [], collections.Counter(), collections.Counter()
    rejected_rows, pairs = [], []
    rng = random.Random(0)
    with ThreadPoolExecutor(args.workers) as ex:
        for i, (item, layout, kind, reasons, bad) in enumerate(ex.map(work, jobs), 1):
            kinds[kind] += 1
            fails.update(reasons)
            if bad:
                prompt = C.layout_messages(item)
                rejected_rows.append({"id": item["id"], "attrs": item["attrs"], "accepted": layout is not None,
                                      "messages": prompt, "rejected": bad})
                if layout is not None:                  # 같은 입력에 채택 출력과 거절 출력이 둘 다 있으면 선호 쌍
                    pairs.append({"id": item["id"], "prompt": prompt, "chosen": C.dumps(layout),
                                  "rejected": bad[0]["output"], "rejected_reasons": bad[0]["reasons"]})
            if layout is not None:
                msgs = C.layout_messages(item) + [{"role": "assistant", "content": C.dumps(layout)}]
                rows.append({"id": item["id"], "attrs": item["attrs"], "source": f"teacher-{kind}", "messages": msgs})
                want_edit = rng.random() < args.edit_ratio
                if want_edit:                           # 수정 요청 예시
                    ed = A.make_edit(layout, rng)
                    if ed:
                        rows.append({"id": item["id"] + "-edit", "source": "edit", "messages": msgs + [
                            {"role": "user", "content": ed[0]}, {"role": "assistant", "content": C.dumps(ed[1])}]})
                # 학습 버전: 교사 응답 + 코드가 붙인 갈림길 = 학생의 정답
                sd = C.item_seed(item["id"])
                full, k = A.build_full(layout, sd)
                if full is not None and all(A.check_intent(item["attrs"], full).values()):
                    fmsgs = C.layout_messages(item, full=True) + [{"role": "assistant", "content": C.dumps(full)}]
                    rows_full.append({"id": item["id"], "attrs": item["attrs"], "source": f"teacher-{kind}+code", "messages": fmsgs})
                    if want_edit:
                        ed = A.make_edit_full(full, rng, sd, first=k)
                        if ed:
                            rows_full.append({"id": item["id"] + "-edit", "source": "edit", "messages": fmsgs + [
                                {"role": "user", "content": ed[0]}, {"role": "assistant", "content": C.dumps(ed[1])}]})
            if i % 200 == 0:
                print(f"  {i}/{len(pool)}  채택 {kinds['clean'] + kinds['fixed']}")

    C.write_jsonl(args.out, rows)
    C.write_jsonl(args.out.replace(".jsonl", "_full.jsonl"), rows_full)
    C.write_jsonl(args.out.replace(".jsonl", "_rejected.jsonl"), rejected_rows)
    C.write_jsonl(os.path.join(os.path.dirname(args.out) or ".", "dpo_pairs.jsonl"), pairs)
    accepted = kinds["clean"] + kinds["fixed"]
    stats = {"pool": len(pool), "accepted": accepted, "accept_rate": round(accepted / max(1, len(pool)), 3),
             "clean": kinds["clean"], "fixed": kinds["fixed"], "rejected": kinds["rejected"],
             "edit_examples": sum(1 for r in rows if r["source"] == "edit"),
             "full_examples": sum(1 for r in rows_full if r["source"] != "edit"),
             "full_edit_examples": sum(1 for r in rows_full if r["source"] == "edit"),
             "full_with_branch": sum(1 for r in rows_full if r["source"] != "edit" and json.loads(r["messages"][-1]["content"])["branch_count"] > 0),
             "n_samples": args.n_samples, "n_samples_focus": args.n_samples_focus, "focus": sorted(focus),
             "focus_items": sum(1 for it in pool if is_focus(it)),
             "rejected_items": len(rejected_rows), "dpo_pairs": len(pairs),
             "reject_reasons": dict(fails.most_common())}
    with open(args.out.replace(".jsonl", "_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
