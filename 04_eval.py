"""
4단계: 평가.

같은 평가 입력(data/eval.jsonl)으로 여러 모델을 비교하기 위한 스크립트. vLLM에 떠 있는 모델 하나를 평가한다.

  - 규칙 준수율   : 보정 전 원본 출력이 필수 규칙을 모두 지킨 비율
  - 전투 수 일치율: 요청한 전투 수와 원본 출력의 전투 수가 같은 비율
  - 의도 반영률   : 언급된 속성(테마, 밀도, 길 모양·너비, 전투 크기·배치)을 원본 출력이 반영한 비율 (항목별 + 전체)
  - 보정 후 통과율: 자동 보정을 거친 뒤 규칙과 의도를 모두 만족한 비율
  - 갈림길 배치 성공률: (기본 버전) 모델이 정한 갈림길 개수를 코드가 실제로 다 놓은 비율
  - 응답 시간     : 요청 하나를 순차로 보냈을 때 걸린 시간 (평균, 중앙값)

  --full을 주면 학습 버전(모델이 갈림길 좌표까지 직접 출력)으로 평가한다. 이때 규칙 준수율에는
  갈림길 규칙까지 포함되고, 아래 항목이 추가된다.
  - 갈림길 규칙 준수율: 갈림길이 있는 출력 중, 갈림길 규칙(꺾이는 지점에서 시작, 다른 길·구역과 겹치지 않음 등)을 모두 지킨 비율

사용: python 04_eval.py --model student --tag student_4b
      python 04_eval.py --model student_full --tag student_full --full
"""
import argparse
import collections
import copy
import json
import os
import random
import statistics

import attributes as A
import common as C
import pcg_core as core


def evaluate_one(client, model, item, use_schema, full=False):
    attrs = item.get("attrs")                         # 사람이 쓴 평가 입력처럼 속성이 없으면 의도 판정은 건너뛰고 규칙만 본다
    rec = {"id": item["id"], "has_attrs": bool(attrs), "json_ok": False, "raw_valid": False, "intent": {}, "after_fix_ok": False, "rule_errors": []}
    fmt = (C.LAYOUT_FORMAT_FULL if full else C.LAYOUT_FORMAT) if use_schema else None
    try:
        text, sec, ntok = C.chat(client, model, C.layout_messages(item, full=full), fmt, temperature=0.0,
                                 max_tokens=2400 if full else 1800)
    except Exception as e:
        rec["error"] = str(e)
        return rec
    rec["latency"], rec["tokens"] = sec, ntok
    try:
        raw = json.loads(text.strip().removeprefix("```json").removesuffix("```").strip())
        final = core.finalize(raw) if full else A.strip_count(raw)
        errs = core.validate(final)
        intent = A.check_intent(attrs, raw if full else A.strip_count(raw)) if attrs else {}
    except Exception:
        return rec                                     # JSON이 깨졌거나 필수 필드가 없음
    rec.update(json_ok=True, raw_valid=not errs, intent=intent, rule_errors=errs, output_raw=raw)
    if full:                                           # 모델이 직접 만든 갈림길에 대한 판정
        rec["has_branch"] = len(final.get("branch_paths") or []) > 0
        rec["branch_valid"] = not any("갈림길" in e for e in errs)
    try:                                               # 앱과 같은 보정을 거친 뒤의 결과
        if full:
            out, notes = core._fix_full(raw, 0, core.COMBAT_GAP_MAX, "모델이 정함", "rejoin")
            ok_intent = all(A.check_intent(attrs, core.to_model_format(out)).values()) if attrs else True
        else:
            out = copy.deepcopy(raw)
            n_b = int(out.get("branch_count", 0))
            notes = core.fix_code(out, 0, core.COMBAT_GAP_MAX, scatter=False)
            # 의도 판정은 모델이 정한 값으로 한다. 코드가 갈림길을 요청 개수만큼 놓았는지는 모델 탓이 아니므로 따로 센다.
            chk = {k: v for k, v in out.items() if k != "branch_paths"}
            ok_intent = all(A.check_intent(attrs, dict(chk, branch_count=n_b)).values()) if attrs else True
            if n_b > 0:
                rec["branch_placed"] = len(out.get("branch_paths") or []) == min(n_b, core.BRANCH_MAX)
        rec["after_fix_ok"] = not core.validate(out) and ok_intent
        rec["output_fixed"], rec["fix_notes"] = out, notes   # 눈으로 확인할 수 있게 보정 후 레이아웃과 보정 내역도 남긴다
    except Exception:
        pass
    return rec


def rule_kind(msg):
    for key, name in (("겹침: ", "path_overlap"), ("spawn과 goal이 너무", "spawn_goal_dist"), ("시작점", "spawn_pos"),
                      ("끝점", "goal_pos"), ("spawn 또는 goal과 겹침", "zone_on_endpoint"),
                      ("전투 영역끼리", "combat_overlap"), ("위험 구역이 다른", "danger_overlap"), ("갈림길", "branch"), ("너무 멂", "combat_far"),
                      ("개수", "area_count"), ("범위 밖", "range"), ("맵 밖", "out_of_map"), ("짧음", "path_short")):
        if key in msg:
            return name
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default=None, help="결과 파일 이름 (기본: 모델 이름)")
    ap.add_argument("--eval", default="data/eval.jsonl")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--no_schema", action="store_true", help="JSON 형식 강제 없이 평가 (형식 자체를 얼마나 잘 지키는지 확인)")
    ap.add_argument("--full", action="store_true", help="학습 버전으로 평가 (모델이 갈림길 좌표까지 직접 출력)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    items = C.read_jsonl(args.eval)
    if args.limit:
        items = items[:args.limit]
    client = C.make_client(args.base_url)
    C.chat(client, args.model, [{"role": "user", "content": "준비"}], max_tokens=4)   # 첫 요청의 준비 시간이 측정에 섞이지 않게

    recs = []
    for i, it in enumerate(items, 1):                  # 응답 시간을 재기 위해 하나씩 순서대로 보낸다
        recs.append(evaluate_one(client, args.model, it, not args.no_schema, args.full))
        if i % 25 == 0:
            print(f"  {i}/{len(items)}")

    n = len(recs)
    n_attrs = sum(r["has_attrs"] for r in recs)
    per_attr, per_tot, rules = collections.Counter(), collections.Counter(), collections.Counter()
    for r in recs:
        for k, v in r["intent"].items():
            per_tot[k] += 1
            per_attr[k] += bool(v)
        rules.update({rule_kind(e) for e in r["rule_errors"]})
    lat = [r["latency"] for r in recs if "latency" in r]
    tok = sum(r.get("tokens", 0) for r in recs)
    pct = lambda x: round(100 * x / max(1, n), 1)
    summary = {
        "tag": args.tag or args.model, "model": args.model, "n": n, "schema_enforced": not args.no_schema,
        "version": "full" if args.full else "code",
        "json_ok_%": pct(sum(r["json_ok"] for r in recs)),
        "rule_valid_%": pct(sum(r["raw_valid"] for r in recs)),
        "count_match_%": round(100 * per_attr["count"] / max(1, per_tot["count"]), 1),
        "intent_all_%": (round(100 * sum(bool(r["intent"]) and all(r["intent"].values()) for r in recs if r["has_attrs"])
                               / n_attrs, 1) if n_attrs else None),   # 속성이 있는 입력만 (JSON이 깨진 출력은 실패로 센다)
        "with_attrs_n": n_attrs,
        "after_fix_ok_%": pct(sum(r["after_fix_ok"] for r in recs)),
        "intent_by_attr_%": {k: round(100 * per_attr[k] / per_tot[k], 1) for k in sorted(per_tot)},
        "intent_by_attr_n": dict(sorted(per_tot.items())),
        "rule_violations": dict(rules.most_common()),
        "latency_mean_s": round(statistics.mean(lat), 2) if lat else None,
        "latency_median_s": round(statistics.median(lat), 2) if lat else None,
        "tokens_per_s": round(tok / sum(lat), 1) if lat else None,
    }
    placed = [r["branch_placed"] for r in recs if "branch_placed" in r]
    if placed:                                         # 기본 버전: 모델이 요청한 갈림길 개수를 코드가 다 놓은 비율
        summary["branch_placed_%"] = round(100 * sum(placed) / len(placed), 1)
        summary["branch_placed_n"] = len(placed)
    if args.full:
        ratio = lambda key, cond: round(100 * sum(bool(r.get(key)) for r in recs if r.get(cond)) / max(1, sum(bool(r.get(cond)) for r in recs)), 1)
        summary.update({
            "branch_valid_%": ratio("branch_valid", "has_branch"), "branch_outputs_n": sum(bool(r.get("has_branch")) for r in recs),
        })
    os.makedirs(args.out_dir, exist_ok=True)
    name = (args.tag or args.model).replace("/", "_")
    with open(f"{args.out_dir}/{name}.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": recs}, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
