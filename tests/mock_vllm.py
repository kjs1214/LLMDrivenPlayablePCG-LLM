"""
GPU 없이 파이프라인의 흐름만 확인하기 위한 가짜 vLLM 서버 (규칙 기반).
  - 발화 작성 요청: [언급할 내용]을 그대로 이어 붙여 돌려준다.
  - 속성 추출 요청: 위 문장에서 속성을 되찾는다.
  - 레이아웃 요청: 되찾은 속성으로 레이아웃을 만들어 돌려준다 (일부는 일부러 망가뜨림).
실행: python tests/mock_vllm.py  (포트 8000)
"""
import json, os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import uvicorn
from fastapi import FastAPI, Request
import attributes as A

app = FastAPI()
PHRASES = {}
for theme in A.THEMES:
    for tree in ("low", "mid", "high"):
        for shape in ("straight", "gentle", "winding"):
            for width in ("narrow", "wide"):
                for size in ("small", "large", "increasing"):
                    for pacing in ("front", "back", "even"):
                        a = {"theme": theme, "tree": tree, "rock": tree, "grass": tree, "shape": shape, "width": width,
                             "count": 2, "size": size, "pacing": pacing,
                             "mention": ["theme", "tree", "rock", "grass", "shape", "width", "count", "size", "pacing"]}
                        d = A.describe_attrs(a)
                        env = d["env"]
                        PHRASES[env[0]] = ("theme", theme); PHRASES[env[1]] = ("tree", tree)
                        PHRASES[env[2]] = ("rock", tree); PHRASES[env[3]] = ("grass", tree)
                        PHRASES[d["path"][0]] = ("shape", shape); PHRASES[d["path"][1]] = ("width", width)
                        PHRASES[d["flow"][1]] = ("size", size); PHRASES[d["flow"][2]] = ("pacing", pacing)


def extract(text):
    got = {k: "none" for k in ("theme", "tree", "rock", "grass", "shape", "width", "branch", "count", "danger", "size", "pacing")}
    for ph, (k, v) in PHRASES.items():
        if ph in text:
            got[k] = v
    m = re.search(r"전투가 (\d)번", text)
    if m: got["count"] = m.group(1)
    if "전투 없이" in text: got["count"] = "0"
    m = re.search(r"갈림길\(샛길\)이 (\d)개", text)
    if m: got["branch"] = m.group(1)
    if "갈림길(샛길)이 하나" in text: got["branch"] = "1"
    m = re.search(r"위험 구역\(함정 지대\)이 (\d)곳", text)
    if m: got["danger"] = m.group(1)
    if "위험 구역 없이" in text: got["danger"] = "0"
    return got


def to_attrs(got, rng):
    a = A.sample_attrs(rng)
    a["mention"] = [k for k, v in got.items() if v != "none"]
    for k, v in got.items():
        if v != "none":
            a[k] = int(v) if k in ("count", "branch", "danger") else v
    if got["count"] == "none": a["count"] = 1
    a["branch"] = int(got["branch"]) if got["branch"] != "none" else 0
    a["danger"] = int(got["danger"]) if got["danger"] != "none" else 1
    if a["count"] == 0: a["size"], a["pacing"] = "medium", "even"
    if a["count"] < 2 and a["size"] == "increasing": a["size"] = "medium"
    return a


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": os.environ.get("MOCK_MODEL", "mock"), "object": "model"}]}


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    user = body["messages"][-1]["content"]
    name = (body.get("response_format") or {}).get("json_schema", {}).get("name", "")
    rng = random.Random(hash(user) % 10**9 + int(body.get("seed") or 0))
    if name == "dialogue":
        lines = [l[2:].split(") ", 1)[1] for l in user.split("\n") if l.startswith("- (")]
        env = [l for l in user.split("\n") if l.startswith("- (환경)")]
        path = [l for l in user.split("\n") if l.startswith("- (길)")]
        flow = [l for l in user.split("\n") if l.startswith("- (전투 흐름)")]
        j = lambda ls: ", ".join(x.split(") ", 1)[1] for x in ls)
        out = {"player": ", ".join(lines), "answers": [j(env), j(path), j(flow)]}
    elif name == "attrs":
        out = extract(user)
    elif name == "level_layout_full":
        a = to_attrs(extract(user), rng)
        base = A.build_layout(a, rng) or A.build_layout(A.sample_attrs(rng), rng)
        out, _ = A.build_full(base, rng.randint(0, 10**6))
        if out is None:
            base["branch_count"] = 0
            out, _ = A.build_full(base, 1)
        if rng.random() < 0.25 and out["branch_paths"]:      # 일부러 틀리게: 갈림길 시작점을 엉뚱한 곳으로
            out["branch_paths"][0]["normalized_points"][0] = {"x": 0.5, "y": 0.5}
    elif name == "level_layout":
        a = to_attrs(extract(user), rng)
        out = A.build_layout(a, rng) or A.build_layout(A.sample_attrs(rng), rng)
        if rng.random() < 0.3:                          # 일부러 틀리게: 전투 하나 빼거나 테마 바꾸기
            idx = [i for i, x in enumerate(out["areas"]) if x["area_type"] == "combat"]
            if rng.random() < 0.5 and idx:
                out["areas"].pop(idx[0])
            else:
                out["theme"] = rng.choice(A.THEMES)
    else:
        out = {"ok": True}
    time.sleep(0.01)
    return {"id": "mock", "object": "chat.completion", "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(out, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300}}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)), log_level="warning")
