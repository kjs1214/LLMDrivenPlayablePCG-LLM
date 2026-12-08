"""
1단계: 입력 데이터 만들기.

속성(테마, 길 모양, 전투 수 등)을 무작위로 뽑고, vLLM에 떠 있는 모델에게 그 속성을 표현하는
플레이어의 말(대화 형식 + 질문 3개 답변 형식)을 쓰게 한다. 쓴 말에서 속성을 다시 뽑아 보고(검증)
원래 속성과 맞는 것만 남긴다.

출력:
  data/seed.jsonl       교사 튜닝용 소량 쌍 데이터 (입력 + 코드로 만든 정답 레이아웃 = 역방향 생성)
  data/seed_full.jsonl  같은 데이터의 학습 버전 (정답에 갈림길 좌표까지 포함)
  data/pool.jsonl  교사가 생성할 대량 입력 (정답 없음, 속성만 있음)
  data/eval.jsonl  평가용 입력 (학습에 쓰지 않음)

사용: python 01_make_inputs.py --model Qwen/Qwen3-14B --n_seed 300 --n_pool 2500 --n_eval 150

목표 수를 못 채우면 부족한 만큼 요청을 더 보내 채운다 (최대 3번 더).
--focus로 지정한 속성(기본 없음)은 seed와 pool에서만 더 자주 언급되게 뽑는다. eval은 예전과 같은 분포를 유지한다.
seed(기본 버전)는 앱의 후처리에서 갈림길이 실제로 다 놓이는 레이아웃만 정답으로 쓴다.
"""
import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

import attributes as A
import common as C

STYLES = [
    "친구에게 말하듯 편한 반말", "공손한 존댓말", "짧고 무심한 한두 마디", "들뜬 말투로 조금 길게",
    "게임을 많이 해본 사람의 익숙한 말투", "머뭇거리며 추측하는 말투", "묘사를 즐기는 사람의 생생한 말투",
]
NPC_LINES = [
    "다음 구역은 어떤 곳일 것 같아?", "이 앞에는 뭐가 펼쳐져 있을까?", "다음에 갈 곳이 어떤 모습일지 말해줘.",
    "앞길이 어떨 것 같은지 얘기해 봐.", "다음 지역 분위기는 어때 보여?",
]

WRITER_SYSTEM = """너는 게임 속 플레이어의 대사를 쓰는 작가다. NPC가 "다음 구역이 어떤 곳일 것 같은지" 묻고, 플레이어가 대답한다.
주어진 [언급할 내용]을 플레이어가 자기 말로 자연스럽게 표현하도록 써라.

규칙:
- [언급할 내용]에 있는 것은 빠짐없이 표현하고, 목록에 없는 환경·길·전투 정보는 절대 덧붙이지 않는다.
- 전투 횟수 외에는 숫자를 쓰지 않는다. 밀도나 크기는 "빽빽한", "듬성듬성", "구불구불", "울퉁불퉁" 같은 의태어, 비유, 일상 표현으로 나타낸다.
- 목록의 문장을 그대로 베끼지 말고 매번 다른 표현을 쓴다.
- player는 지정된 말투로 한 번에 말하는 대사다.
- answers는 같은 내용을 질문 3개에 나눠 짧게 답한 것이다: [환경에 대한 답, 길 모양에 대한 답, 전투 흐름에 대한 답].
  해당 질문에 대해 언급할 내용이 없으면 빈 문자열 ""로 둔다.
JSON만 출력한다."""

WRITER_FORMAT = {"type": "json_schema", "json_schema": {"name": "dialogue", "schema": {
    "type": "object",
    "properties": {
        "player": {"type": "string"},
        "answers": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
    },
    "required": ["player", "answers"], "additionalProperties": False}}}

EXTRACT_SYSTEM = """플레이어의 말에서 다음 구역에 대해 "명시적으로 언급된" 속성만 뽑아라. 언급되지 않았으면 반드시 "none"으로 둔다. 추측하지 않는다.
- theme: 숲 forest, 초원·들판 grassland, 사막 desert, 설원·눈 snow
- tree / rock / grass: 나무 / 바위 / 풀의 양. 거의 없음·적음 low, 적당함 mid, 많음·빽빽함·무성함 high
- shape: 길이 곧음 straight, 완만하게 휨 gentle, 구불구불·꼬불꼬불 winding
- width: 좁은 길 narrow, 넓은 길 wide
- branch: 갈림길·샛길·갈래길의 개수 (개수 없이 있다고만 하면 "1")
- count: 전투 횟수 ("전투 없음"이면 "0")
- danger: 위험 구역·함정 지대의 개수 ("위험 구역 없음", "안전함"이면 "0")
- size: 전투가 작음·가벼움 small, 큼·격렬함 large, 뒤로 갈수록 커짐 increasing
- pacing: 전투가 초반에 몰림 front, 후반·도착 직전에 몰림 back, 고르게 나뉨 even
JSON만 출력한다."""

_E = lambda *v: {"type": "string", "enum": list(v) + ["none"]}
EXTRACT_FORMAT = {"type": "json_schema", "json_schema": {"name": "attrs", "schema": {
    "type": "object",
    "properties": {
        "theme": _E("forest", "grassland", "desert", "snow"),
        "tree": _E("low", "mid", "high"), "rock": _E("low", "mid", "high"), "grass": _E("low", "mid", "high"),
        "shape": _E("straight", "gentle", "winding"), "width": _E("narrow", "wide"), "branch": _E("1", "2", "3"),
        "count": _E("0", "1", "2", "3", "4"), "danger": _E("0", "1", "2", "3"),
        "size": _E("small", "large", "increasing"), "pacing": _E("front", "back", "even"),
    },
    "required": ["theme", "tree", "rock", "grass", "shape", "width", "branch", "count", "danger", "size", "pacing"],
    "additionalProperties": False}}}


def expected(a):
    """작가가 지시대로 썼다면 추출기가 돌려줘야 하는 값."""
    m = a["mention"]
    e = {k: (a[k] if k in m else "none") for k in ("theme", "tree", "rock", "grass", "shape", "width", "size", "pacing")}
    e["count"] = str(a["count"]) if "count" in m else "none"
    e["branch"] = str(a["branch"]) if "branch" in m else "none"
    e["danger"] = str(a["danger"]) if "danger" in m else "none"
    return e


def verify(client, model, a, player):
    """쓴 대사에서 속성을 다시 뽑아 원래 속성과 비교. 어긋난 속성 이름 목록을 돌려준다."""
    text, _, _ = C.chat(client, model, [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": player}],
                        EXTRACT_FORMAT, temperature=0.0, max_tokens=200)
    got, exp = json.loads(text), expected(a)
    bad = []
    for k, v in exp.items():
        if v != "none" and got.get(k) != v:
            bad.append(k)                              # 언급하라고 한 것이 빠졌거나 다르게 표현됨
        elif v == "none" and got.get(k) != "none" and k in ("theme", "shape", "width", "branch", "count", "danger", "size", "pacing"):
            bad.append(k + "+")                        # 시키지 않은 내용을 덧붙임 (밀도는 테마에서 연상될 수 있어 봐준다)
    return bad


def make_one(args):
    client, model, item_id, seed, do_verify, focus, boost, need_fit = args
    rng = random.Random(seed)
    for _ in range(4):                                 # 실패하면 속성을 새로 뽑아 다시 시도
        a = A.sample_attrs(rng, focus, boost)
        layout = A.build_layout(a, rng)
        if layout is None:
            continue
        if need_fit and not A.branches_fit(layout, C.item_seed(item_id)):
            continue                                   # 갈림길을 놓을 자리가 없는 정답은 쓰지 않는다 (seed 전용)
        desc = A.describe_attrs(a)
        lines = [f"- (환경) {s}" for s in desc["env"]] + [f"- (길) {s}" for s in desc["path"]] + [f"- (전투 흐름) {s}" for s in desc["flow"]]
        npc = rng.choice(NPC_LINES)
        user = f"NPC의 질문: {npc}\n말투: {rng.choice(STYLES)}\n\n[언급할 내용]\n" + "\n".join(lines)
        try:
            text, _, _ = C.chat(client, model, [{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": user}],
                                WRITER_FORMAT, temperature=0.9, seed=rng.randint(0, 2**31 - 1), max_tokens=400)
            w = json.loads(text)
            player, answers = w["player"].strip(), [s.strip() for s in w["answers"]]
            if len(player) < 4:
                continue
            for i, key in enumerate(("env", "path", "flow")):   # 언급할 내용이 없는 질문의 답은 비운다
                if not desc[key]:
                    answers[i] = ""
            if do_verify and verify(client, model, a, player):
                continue
        except Exception:
            continue
        return {"id": item_id, "attrs": a, "dialogue": {"npc": npc, "player": player}, "answers": answers, "layout": layout}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="vLLM에 떠 있는 모델 이름 (발화 작성용)")
    ap.add_argument("--n_seed", type=int, default=300)
    ap.add_argument("--n_pool", type=int, default=2500)
    ap.add_argument("--n_eval", type=int, default=150)
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no_verify", action="store_true", help="쓴 대사의 속성 재추출 검증을 생략")
    ap.add_argument("--focus", default="", help="seed·pool에서 더 자주 언급할 속성 (쉼표로 구분, 예: shape,size,pacing)")
    ap.add_argument("--focus_boost", type=float, default=1.5, help="focus 속성의 언급 확률 배수 (최대 0.95)")
    ap.add_argument("--max_rounds", type=int, default=3, help="목표 수를 못 채웠을 때 추가로 요청을 보낼 최대 횟수")
    args = ap.parse_args()
    focus = {f.strip() for f in args.focus.split(",") if f.strip()} or None

    client = C.make_client(args.base_url)
    for split, n, offset in (("seed", args.n_seed, 1_000_000), ("pool", args.n_pool, 2_000_000), ("eval", args.n_eval, 3_000_000)):
        if n <= 0:
            continue
        f = focus if split != "eval" else None         # 평가 입력은 분포를 바꾸지 않는다 (이전 결과와 비교할 수 있게)
        rows, sent, rnd = [], 0, 0
        want = int(n * 1.6)
        while len(rows) < n and rnd <= args.max_rounds:
            jobs = [(client, args.model, f"{split}-{i:05d}", args.seed + offset + i, not args.no_verify, f, args.focus_boost, split == "seed")
                    for i in range(sent, sent + want)]
            sent += len(jobs)
            got = 0
            with ThreadPoolExecutor(args.workers) as ex:
                for r in ex.map(make_one, jobs):
                    if r is not None:
                        got += 1
                        if len(rows) < n:
                            rows.append(r)
            rnd += 1
            rate = got / max(1, len(jobs))
            if len(rows) < n:                          # 이번 성공률로 부족분을 채울 만큼 더 보낸다
                want = min(int((n - len(rows)) / max(rate, 0.05) * 1.2) + 1, int(n * 1.6))   # 한 번에 너무 많이 보내지 않게
        print(f"[{split}] 요청 {sent}건 중 {len(rows)}건 확보 (목표 {n}, {rnd}회)" + (" · 언급 늘린 속성: " + ",".join(sorted(f)) if f else ""))

        if split == "seed":                            # 역방향 생성: 코드로 만든 레이아웃이 정답
            out = []
            for r in rows:
                fmt = C.pick_format(r["id"])
                msgs = C.layout_messages(r, fmt) + [{"role": "assistant", "content": C.dumps(r["layout"])}]
                out.append({"id": r["id"], "attrs": r["attrs"], "format": fmt, "source": "reverse", "messages": msgs})
            C.write_jsonl(f"{args.out_dir}/seed.jsonl", out)
            out_full = []
            for r in rows:                             # 학습 버전: 같은 레이아웃에 코드로 갈림길을 붙인 완성본이 정답
                full, _ = A.build_full(r["layout"], C.item_seed(r["id"]))
                if full is None or not all(A.check_intent(r["attrs"], full).values()):
                    continue
                msgs = C.layout_messages(r, C.pick_format(r["id"]), full=True) + [{"role": "assistant", "content": C.dumps(full)}]
                out_full.append({"id": r["id"], "attrs": r["attrs"], "source": "reverse", "messages": msgs})
            C.write_jsonl(f"{args.out_dir}/seed_full.jsonl", out_full)
            print(f"[seed] 학습 버전 정답 {len(out_full)}건 (갈림길을 다 만들지 못한 경우 제외)")
        else:                                          # 정답은 저장하지 않는다 (교사가 생성하거나 평가에만 사용)
            C.write_jsonl(f"{args.out_dir}/{split}.jsonl", [{k: r[k] for k in ("id", "attrs", "dialogue", "answers")} for r in rows])


if __name__ == "__main__":
    main()
