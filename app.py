"""
PCG 레벨 레이아웃 생성기 (단일 파일 Gradio 웹 앱)

필수 규칙만 강제하고 나머지 형태는 자유롭게:
  - 길은 spawn에서 시작해 goal에서 끝나는 하나의 이어진 선
  - 모든 영역은 길 위, 전투 개수는 요청대로, 값은 범위 안
  - 길의 방향·모양·점 개수·시작/끝 위치는 자유

필요 패키지:  pip install gradio openai matplotlib
실행:        python app.py
접속:        ssh -J ... -L 7860:localhost:7860 ...  →  브라우저 http://localhost:7860

환경변수(선택): VLLM_URL (기본 http://localhost:8000/v1), MODEL (기본: 떠 있는 모델 자동 감지)
"""
import copy
import json
import math
import os
import random
import tempfile
import uuid
from datetime import datetime

import gradio as gr
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from openai import OpenAI

# ================================================================ 설정
VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1")
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qa_log.jsonl")
client = OpenAI(base_url=VLLM_URL, api_key="EMPTY")


def detect_model():
    if os.environ.get("MODEL"):
        return os.environ["MODEL"]
    try:
        return client.models.list().data[0].id
    except Exception as e:
        raise SystemExit(f"vLLM 서버({VLLM_URL})에 연결할 수 없습니다. 서버가 떠 있는지 확인하세요.\n{e}")


MODEL = detect_model()

# 범위 상수
MAP_MIN, MAP_MAX = 0.03, 0.97
R_MIN, R_MAX = 0.03, 0.15
W_MIN, W_MAX = 200, 1500
MIN_SPAWN_GOAL = 0.45   # spawn-goal 최소 직선거리 (맵 한 변 대비)
COMBAT_GAP_MAX = 0.12      # 전투 원 가장자리가 길에서 떨어질 수 있는 최대 거리 (필수 규칙)
OFF_PATH_RATIO = (0.2, 0.7)
MIN_PATH_GAP = 0.05        # 길의 서로 다른 구간 사이 최소 간격 (교차 금지 포함)
BRANCH_LEN = (0.12, 0.25)  # 갈림길 길이 범위
BRANCH_MAX = 3             # 갈림길 최대 개수
DANGER_MAX = 3             # 위험 구역 최대 개수
ZONE_TYPES = ("combat", "danger")   # 길 주변에 놓이는 구역 (개수는 종류별로, 배치 규칙은 함께 적용). 갈림길과는 무관하다
MIN_TURN_ANGLE = 25        # 길이 이보다 급하게 꺾여 되돌아가면(헤어핀) 겹친 것으로 봄 (도)  # 맵마다 길 옆으로 빠지는 전투 비율을 이 범위에서 랜덤으로

# ================================================================ 스키마
POINT = {
    "type": "object",
    "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
    "required": ["x", "y"],
    "additionalProperties": False,
}

SCHEMA = {
    "type": "object",
    "properties": {
        "theme": {"type": "string", "enum": ["forest", "grassland", "desert", "snow"]},
        "base_environment": {
            "type": "object",
            "properties": {
                "tree_density": {"type": "number"},
                "rock_density": {"type": "number"},
                "grass_density": {"type": "number"},
            },
            "required": ["tree_density", "rock_density", "grass_density"],
            "additionalProperties": False,
        },
        "main_path": {
            "type": "object",
            "properties": {
                "path_type": {"type": "string", "enum": ["main"]},
                "path_width": {"type": "number"},
                "normalized_points": {"type": "array", "items": POINT, "minItems": 2, "maxItems": 10},
            },
            "required": ["path_type", "path_width", "normalized_points"],
            "additionalProperties": False,
        },
        "combat_count": {"type": "integer"},
        "danger_count": {"type": "integer"},
        "branch_count": {"type": "integer"},
        "areas": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "area_type": {"type": "string", "enum": ["spawn", "combat", "danger", "goal"]},
                    "normalized_center": POINT,
                    "normalized_radius": {"type": "number"},
                    "detail_density": {"type": "number"},
                },
                "required": ["area_type", "normalized_center", "normalized_radius", "detail_density"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["theme", "base_environment", "main_path", "combat_count", "danger_count", "branch_count", "areas"],
    "additionalProperties": False,
}

# ================================================================ 프롬프트
# 형식 참고용 예시 2개. 방향과 모양이 서로 다르게 만들어 한쪽으로 끌리지 않게 한다.
EXAMPLES = [
    {
        "theme": "forest",
        "base_environment": {"tree_density": 0.75, "rock_density": 0.2, "grass_density": 0.5},
        "main_path": {
            "path_type": "main", "path_width": 450,
            "normalized_points": [
                {"x": 0.08, "y": 0.62}, {"x": 0.27, "y": 0.55}, {"x": 0.52, "y": 0.41},
                {"x": 0.78, "y": 0.58}, {"x": 0.92, "y": 0.47},
            ],
        },
        "combat_count": 1,
        "danger_count": 1,
        "branch_count": 0,
        "areas": [
            {"area_type": "spawn", "normalized_center": {"x": 0.08, "y": 0.62}, "normalized_radius": 0.05, "detail_density": 0.2},
            {"area_type": "combat", "normalized_center": {"x": 0.40, "y": 0.48}, "normalized_radius": 0.09, "detail_density": 0.6},
            {"area_type": "danger", "normalized_center": {"x": 0.68, "y": 0.45}, "normalized_radius": 0.05, "detail_density": 0.5},
            {"area_type": "goal", "normalized_center": {"x": 0.92, "y": 0.47}, "normalized_radius": 0.06, "detail_density": 0.4},
        ],
    },
    {
        "theme": "desert",
        "base_environment": {"tree_density": 0.05, "rock_density": 0.65, "grass_density": 0.1},
        "main_path": {
            "path_type": "main", "path_width": 800,
            "normalized_points": [
                {"x": 0.50, "y": 0.92}, {"x": 0.58, "y": 0.70}, {"x": 0.40, "y": 0.50},
                {"x": 0.24, "y": 0.34}, {"x": 0.32, "y": 0.16}, {"x": 0.14, "y": 0.08},
            ],
        },
        "combat_count": 2,
        "danger_count": 1,
        "branch_count": 1,
        "areas": [
            {"area_type": "spawn", "normalized_center": {"x": 0.50, "y": 0.92}, "normalized_radius": 0.04, "detail_density": 0.2},
            {"area_type": "danger", "normalized_center": {"x": 0.53, "y": 0.57}, "normalized_radius": 0.04, "detail_density": 0.5},
            {"area_type": "combat", "normalized_center": {"x": 0.40, "y": 0.50}, "normalized_radius": 0.05, "detail_density": 0.4},
            {"area_type": "combat", "normalized_center": {"x": 0.28, "y": 0.25}, "normalized_radius": 0.12, "detail_density": 0.8},
            {"area_type": "goal", "normalized_center": {"x": 0.14, "y": 0.08}, "normalized_radius": 0.06, "detail_density": 0.5},
        ],
    },
]

SYSTEM = f"""너는 사용자의 자연어 설명을 언리얼 PCG용 레벨 레이아웃 JSON으로 변환한다.

좌표계: 맵 전체를 0~1로 정규화한 2D 평면. x는 왼쪽(0)→오른쪽(1), y는 위(0)→아래(1).

[반드시 지킬 규칙]
- main_path는 spawn에서 시작해 goal에서 끝나는 하나의 이어진 길이다.
  normalized_points의 첫 점이 spawn 중심, 마지막 점이 goal 중심이다.
- spawn과 goal은 직선거리로 {MIN_SPAWN_GOAL} 이상 떨어뜨린다.
- 길은 자기 자신과 교차하지 않는다. 서로 다른 구간끼리 {MIN_PATH_GAP} 이상 떨어지고, 제자리로 확 꺾여 되돌아가지 않는다.
- 모든 좌표는 {MAP_MIN}~{MAP_MAX} 사이.
- combat_count에 사용자가 요청한 전투 횟수를 먼저 적는다. "3회", "세 번", "전투 3개"는 모두 3.
  언급이 없으면 1, "전투 없이"면 0.
- danger_count에는 위험 구역(함정, 독 늪, 낙석처럼 지나가기 위험한 곳) 개수를 적는다. 언급이 없으면 1,
  "위험 구역 없이", "안전한 길"이면 0, 최대 {DANGER_MAX}. areas에 danger를 정확히 danger_count개 넣는다.
  위험 구역은 길 위나 길 가까이에 두고, spawn·goal·전투 구역은 물론 다른 위험 구역과도 겹치지 않게 한다. detail_density는 위험한 정도.
__BRANCH_RULE__
- areas에는 spawn 1개, goal 1개, combat은 정확히 combat_count개.
__COMBAT_RULE__
- 전투·위험 구역은 종류에 상관없이 서로 겹치지 않게 떨어뜨린다 (두 원의 중심 거리가 두 반지름의 합보다 커야 한다).
  전투와 위험 구역은 spawn·goal 원과도 겹치지 않게 한다.
- density와 detail_density는 0.0~1.0, normalized_radius는 {R_MIN}~{R_MAX}, path_width는 {W_MIN}~{W_MAX}(cm).

[자유롭게 정할 것]
- 길의 방향, 모양, 점 개수(2~10개), 시작과 끝의 위치는 맵 어디든 자유다. 왼쪽→오른쪽일 필요 없다.
- 요청이 같아도 매번 새로운 레이아웃을 만든다. 뻔한 배치나 예시의 모양을 반복하지 않는다.
- 전투의 위치 간격, 크기 차이, 밀도 값도 요청에 어긋나지 않는 선에서 자유롭게 정한다.

[말 해석 참고]
- 곧은 길: 점이 적고 방향 변화가 작다. 구불구불한 길: 점이 많고 방향이 자주 바뀐다.
- 넓은 길 path_width 900 이상, 좁은 길 400 이하.
- 크기: 작은 영역 radius 0.03~0.06, 보통 0.06~0.09, 큰 0.10~0.15.
- 전투 강도: 약함 detail_density 0.3~0.4, 보통 0.5~0.6, 격함 0.7~0.9.
- 테마 기본 성향: forest 나무 많음, grassland 나무 적고 풀 많음, desert 풀 거의 없고 바위 많음, snow 풀 거의 없음.

[형식 예시] 형식만 참고하고 값과 모양은 따라하지 않는다.
__EXAMPLES__

사용자가 기존 맵의 수정을 요청하면, 현재 JSON에서 요청된 부분만 바꾸고 나머지는 유지한 전체 JSON을 출력한다.
JSON만 출력한다."""

# 갈림길 좌표를 누가 만드느냐에 따라 프롬프트와 출력 형식이 두 가지다. (위험 구역은 두 버전 모두 모델이 areas에 적는다)
#   기본(full=False): 모델은 갈림길 개수만 정하고, 좌표는 코드가 만든다.
#   학습 버전(full=True): 모델이 갈림길 좌표까지 직접 출력한다 (SCHEMA_FULL).
BRANCH_RULE_CODE = f"""- branch_count에는 갈림길(샛길, 갈래길) 개수를 적는다. 사용자가 갈림길을 말하면 그 개수(개수 없이 말하면 1, 최대 {BRANCH_MAX}),
  언급이 없으면 0. 갈림길의 좌표는 출력하지 않는다 (길이 꺾이는 지점에서 코드가 만들어 붙인다)."""


def build_system(gap, full=False):
    if gap <= 0:
        rule = "- 모든 combat 중심은 길 위(길과의 거리가 normalized_radius 이내)에 둔다."
    else:
        rule = (f"- combat은 길을 따라 원하는 지점에 둔다. 길 위에 걸쳐도 되고 길 옆에 둬도 되지만, "
                f"combat 원의 가장자리가 길에서 {gap} 넘게 떨어지면 안 된다.")
    examples = EXAMPLES_FULL if full else EXAMPLES
    return (SYSTEM.replace("__COMBAT_RULE__", rule)
            .replace("__BRANCH_RULE__", BRANCH_RULE_FULL if full else BRANCH_RULE_CODE)
            .replace("__EXAMPLES__", "\n".join(json.dumps(e, ensure_ascii=False) for e in examples)))


# (질문, 입력 예시, 관련 필드, 답이 비었을 때 안내)
QUESTIONS = [
    ("1. 어떤 환경의 맵인가요? 테마(숲/초원/사막/설원)와 나무·바위·풀의 양",
     "예) 나무가 빽빽한 숲, 풀은 적당히, 바위는 거의 없음",
     "theme, base_environment", "테마와 밀도는 자유롭게 정해라."),
    ("2. 메인 길은 어떤 모양인가요? 곧은지/구불구불한지, 넓은지/좁은지, 갈림길이 있는지",
     "예) 좁고 많이 구불구불한 길, 중간에 샛길 하나",
     "main_path, branch_count", "길 모양은 자유롭게 정하고 갈림길은 두지 마라."),
    ("3. 시작부터 도착까지 어떤 흐름인가요? 전투 횟수, 위치, 규모, 위험 구역",
     "예) 초반은 조용하고, 중반에 작은 전투와 함정 지대, 도착 직전에 큰 전투",
     "combat_count, danger_count, areas", "전투는 1개, 위험 구역은 1개로 하고 배치는 자유롭게 정해라."),
]

# ================================================================ 기하 유틸
def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _closest_on_seg(p, a, b):
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else _clamp(((p["x"] - a["x"]) * dx + (p["y"] - a["y"]) * dy) / L2, 0.0, 1.0)
    return {"x": a["x"] + t * dx, "y": a["y"] + t * dy}, t


def _dist(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def _seg_lengths(pts):
    return [_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]


def dist_to_path(p, pts):
    return min(_dist(p, _closest_on_seg(p, pts[i], pts[i + 1])[0]) for i in range(len(pts) - 1))


def closest_on_path(p, pts):
    return min((_closest_on_seg(p, pts[i], pts[i + 1])[0] for i in range(len(pts) - 1)), key=lambda q: _dist(p, q))


def progress_of(p, pts):
    """점 p를 길에 투영했을 때 전체 길이 대비 진행도(0~1)"""
    segs = _seg_lengths(pts)
    total = sum(segs) or 1.0
    best, best_d, acc = 0.0, 1e9, 0.0
    for i, L in enumerate(segs):
        q, t = _closest_on_seg(p, pts[i], pts[i + 1])
        d = _dist(p, q)
        if d < best_d:
            best_d, best = d, (acc + t * L) / total
        acc += L
    return best


def point_at_progress(pts, t):
    segs = _seg_lengths(pts)
    target, acc = _clamp(t, 0.0, 1.0) * sum(segs), 0.0
    for i, L in enumerate(segs):
        if acc + L >= target and L > 0:
            u = (target - acc) / L
            return {"x": round(pts[i]["x"] + u * (pts[i + 1]["x"] - pts[i]["x"]), 3),
                    "y": round(pts[i]["y"] + u * (pts[i + 1]["y"] - pts[i]["y"]), 3)}
        acc += L
    return dict(pts[-1])

def tangent_at_progress(pts, t):
    segs = _seg_lengths(pts)
    target, acc = _clamp(t, 0.0, 1.0) * sum(segs), 0.0
    last = None
    for i, L in enumerate(segs):
        if L > 0:
            last = ((pts[i + 1]["x"] - pts[i]["x"]) / L, (pts[i + 1]["y"] - pts[i]["y"]) / L)
            if acc + L >= target:
                return last
        acc += L
    return last or (1.0, 0.0)


def path_coords(p, pts):
    """점 p → (길 진행도 t, 길 기준 좌우 오프셋)"""
    t = progress_of(p, pts)
    q = point_at_progress(pts, t)
    tx, ty = tangent_at_progress(pts, t)
    return t, (p["x"] - q["x"]) * (-ty) + (p["y"] - q["y"]) * tx


def place_on_path(pts, t, off):
    """(진행도, 오프셋) → 좌표"""
    q = point_at_progress(pts, t)
    tx, ty = tangent_at_progress(pts, t)
    return {"x": round(_clamp(q["x"] - ty * off, MAP_MIN, MAP_MAX), 3),
            "y": round(_clamp(q["y"] + tx * off, MAP_MIN, MAP_MAX), 3)}


# ================================================================ 길 자기 겹침
def _orient(a, b, c):
    return (b["x"] - a["x"]) * (c["y"] - a["y"]) - (b["y"] - a["y"]) * (c["x"] - a["x"])


def _segs_cross(a, b, c, d):
    return (_orient(a, b, c) * _orient(a, b, d) < 0) and (_orient(c, d, a) * _orient(c, d, b) < 0)


def _seg_seg_dist(a, b, c, d):
    if _segs_cross(a, b, c, d):
        return 0.0
    return min(_dist(a, _closest_on_seg(a, c, d)[0]), _dist(b, _closest_on_seg(b, c, d)[0]),
               _dist(c, _closest_on_seg(c, a, b)[0]), _dist(d, _closest_on_seg(d, a, b)[0]))


def _turn_angle(a, b, c):
    """b에서의 사잇각(도). 180이면 직진, 0에 가까우면 제자리로 되돌아감"""
    v1, v2 = (a["x"] - b["x"], a["y"] - b["y"]), (c["x"] - b["x"], c["y"] - b["y"])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return 180.0
    cos = _clamp((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2), -1.0, 1.0)
    return math.degrees(math.acos(cos))


def path_overlaps(pts):
    """겹치는 곳 목록: ('cross'|'near', i, j) 또는 ('hairpin', i, i+1)"""
    out = []
    n = len(pts) - 1
    for i in range(n):
        for j in range(i + 2, n):
            dd = _seg_seg_dist(pts[i], pts[i + 1], pts[j], pts[j + 1])
            if dd < MIN_PATH_GAP:
                out.append(("cross" if dd == 0 else "near", i, j))
    for i in range(1, len(pts) - 1):
        if _turn_angle(pts[i - 1], pts[i], pts[i + 1]) < MIN_TURN_ANGLE:
            out.append(("hairpin", i - 1, i))
    return out


def untangle_path(pts):
    """양 끝점(spawn, goal)은 고정하고 길의 자기 겹침을 없앤다. 보정 내역 반환."""
    notes = []
    if not path_overlaps(pts):
        return notes

    # 1단계: 교차하는 두 구간 사이를 뒤집어 매듭 풀기 (2-opt)
    for _ in range(30):
        cross = next((o for o in path_overlaps(pts) if o[0] == "cross"), None)
        if cross is None:
            break
        _, i, j = cross
        pts[i + 1:j + 1] = pts[i + 1:j + 1][::-1]
        notes.append("교차하는 길 구간의 순서를 바꿔 매듭을 풂")
    if not path_overlaps(pts):
        return notes[:1]

    # 2단계: 너무 가깝거나 급하게 꺾이는 곳의 중간 점을 하나씩 제거
    for _ in range(len(pts)):
        ov = path_overlaps(pts)
        if not ov or len(pts) <= 3:
            break
        _, i, j = ov[0]
        cand = [k for k in (i + 1, j, j + 1, i) if 0 < k < len(pts) - 1]
        best = min(cand, key=lambda k: len(path_overlaps(pts[:k] + pts[k + 1:])))
        del pts[best]
        notes.append("겹치는 곳의 길 점을 제거")
    if not path_overlaps(pts):
        return list(dict.fromkeys(notes))

    # 3단계(최후): 시작→끝 방향으로 한쪽으로만 나아가는 길로 정리 (구조적으로 겹칠 수 없음)
    start, end = pts[0], pts[-1]
    L = _dist(start, end) or 1.0
    ux, uy = (end["x"] - start["x"]) / L, (end["y"] - start["y"]) / L
    inner = sorted(pts[1:-1], key=lambda p: (p["x"] - start["x"]) * ux + (p["y"] - start["y"]) * uy)
    mono, last = [start], 0.0
    for p in inner:
        proj = (p["x"] - start["x"]) * ux + (p["y"] - start["y"]) * uy
        if proj - last >= MIN_PATH_GAP and proj <= L - MIN_PATH_GAP:
            mono.append(p)
            last = proj
    mono.append(end)
    while path_overlaps(mono) and len(mono) > 2:
        del mono[1 + max(range(len(mono) - 2), key=lambda k: 180 - _turn_angle(mono[k], mono[k + 1], mono[k + 2]))]
    if len(mono) < 3:  # 가운데 점 하나로 완만하게
        mono.insert(1, {"x": round((start["x"] + end["x"]) / 2 - uy * 0.08, 3),
                        "y": round((start["y"] + end["y"]) / 2 + ux * 0.08, 3)})
    pts[:] = mono
    notes.append("길이 계속 겹쳐서 시작→끝 방향으로 나아가는 형태로 정리")
    return list(dict.fromkeys(notes))


# ================================================================ 검증 (필수 규칙만)
def _overlap(a, b):
    return _dist(a["normalized_center"], b["normalized_center"]) < a["normalized_radius"] + b["normalized_radius"]


def validate(d, gap=COMBAT_GAP_MAX):
    errs = []
    for k, v in d["base_environment"].items():
        if not 0 <= v <= 1:
            errs.append(f"{k}={v} 범위 밖 (0~1)")

    path = d["main_path"]
    pts = path["normalized_points"]
    if not W_MIN <= path["path_width"] <= W_MAX:
        errs.append(f"path_width={path['path_width']} 범위 밖 ({W_MIN}~{W_MAX})")
    if len(pts) < 2:
        return errs + ["경로 점이 2개 미만"]
    for p in pts:
        if not (MAP_MIN <= p["x"] <= MAP_MAX and MAP_MIN <= p["y"] <= MAP_MAX):
            errs.append(f"경로 점 ({p['x']:.2f}, {p['y']:.2f}) 맵 밖")
    ov = path_overlaps(pts)
    if ov:
        kinds = {"cross": "교차", "near": "너무 가까움", "hairpin": "급하게 되돌아감"}
        errs.append("길이 스스로 겹침: " + ", ".join(sorted({kinds[o[0]] for o in ov})) + f" ({len(ov)}곳)")
    if sum(_seg_lengths(pts)) < 0.4:
        errs.append("길이 너무 짧음 (전체 길이 0.4 미만)")

    spawns = [a for a in d["areas"] if a["area_type"] == "spawn"]
    goals = [a for a in d["areas"] if a["area_type"] == "goal"]
    combats = [a for a in d["areas"] if a["area_type"] == "combat"]
    if len(spawns) != 1:
        errs.append(f"spawn 개수 {len(spawns)} (1개여야 함)")
    if len(goals) != 1:
        errs.append(f"goal 개수 {len(goals)} (1개여야 함)")

    for a in d["areas"]:
        if not R_MIN <= a["normalized_radius"] <= R_MAX:
            errs.append(f"{a['area_type']} radius={a['normalized_radius']} 범위 밖")
    if spawns and _dist(spawns[0]["normalized_center"], pts[0]) > 0.01:
        errs.append("spawn이 길의 시작점에 있지 않음")
    if goals and _dist(goals[0]["normalized_center"], pts[-1]) > 0.01:
        errs.append("goal이 길의 끝점에 있지 않음")
    if _dist(pts[0], pts[-1]) < MIN_SPAWN_GOAL:
        errs.append(f"spawn과 goal이 너무 가까움 (직선거리 {_dist(pts[0], pts[-1]):.2f} < {MIN_SPAWN_GOAL})")
    zones = [a for a in d["areas"] if a["area_type"] in ZONE_TYPES]
    for a in zones:
        dd = dist_to_path(a["normalized_center"], pts)
        lim = a["normalized_radius"] + gap
        if dd > lim + 1e-3:
            errs.append(f"{a['area_type']} 영역이 길에서 너무 멂 (중심 거리 {dd:.3f}, 허용 {lim:.3f})")
    for i in range(len(zones)):
        for j in range(i + 1, len(zones)):
            a, b = zones[i], zones[j]
            if _overlap(a, b):
                errs.append("전투 영역끼리 겹침" if a["area_type"] == b["area_type"] == "combat" else "위험 구역이 다른 구역과 겹침")
    for a in zones:                                       # 전투·위험 구역은 시작·도착 지점을 덮으면 안 된다
        if any(_overlap(a, e) for e in spawns + goals):
            errs.append(("전투 영역이" if a["area_type"] == "combat" else "위험 구역이") + " spawn 또는 goal과 겹침")
    errs += _branch_errors(d)
    return errs

# ================================================================ 자동 보정 (필수 규칙 복구)
def _push_end_away(pts, rng):
    """길의 끝점이 시작점에서 MIN_SPAWN_GOAL 이상 떨어지도록 끝점을 옮긴다. 옮겼으면 True."""
    start, end = pts[0], pts[-1]
    if _dist(start, end) >= MIN_SPAWN_GOAL:
        return False
    # 원래 끝점 방향을 우선으로, 안 되면 다른 방향 중 원래 끝점에 가장 가까운 후보를 고른다
    base = math.atan2(end["y"] - start["y"], end["x"] - start["x"]) if _dist(start, end) > 1e-6 \
        else math.atan2(0.5 - start["y"], 0.5 - start["x"])
    best = None
    for k in range(36):
        ang = base + math.radians(10 * ((k + 1) // 2) * (1 if k % 2 else -1))
        for dist in (MIN_SPAWN_GOAL + 0.05, MIN_SPAWN_GOAL + 0.01):
            c = {"x": round(start["x"] + dist * math.cos(ang), 3), "y": round(start["y"] + dist * math.sin(ang), 3)}
            if MAP_MIN <= c["x"] <= MAP_MAX and MAP_MIN <= c["y"] <= MAP_MAX and _dist(start, c) >= MIN_SPAWN_GOAL:
                best = c
                break
        if best:
            break
    if best is None:  # 시작점이 이상한 위치면 맵 중심 반대편 모서리 쪽으로
        best = {"x": MAP_MAX if start["x"] < 0.5 else MAP_MIN, "y": MAP_MAX if start["y"] < 0.5 else MAP_MIN}
    pts[-1] = {"x": round(best["x"], 3), "y": round(best["y"], 3)}
    return True


def auto_fix(d, rng, gap=COMBAT_GAP_MAX):
    notes = []
    env = d["base_environment"]
    for k in env:
        v = round(_clamp(env[k], 0.0, 1.0), 3)
        if v != env[k]:
            notes.append(f"{k} {env[k]} → {v}")
            env[k] = v

    path = d["main_path"]
    w = _clamp(path["path_width"], W_MIN, W_MAX)
    if w != path["path_width"]:
        notes.append(f"path_width {path['path_width']} → {w}")
        path["path_width"] = w

    # 경로: 맵 안으로, 연속 중복 점 제거, 최소 3점 (순서는 건드리지 않음)
    pts = path["normalized_points"]
    for p in pts:
        p["x"], p["y"] = _clamp(p["x"], MAP_MIN, MAP_MAX), _clamp(p["y"], MAP_MIN, MAP_MAX)
    cleaned = [pts[0]]
    for p in pts[1:]:
        if _dist(p, cleaned[-1]) < MIN_PATH_GAP:
            notes.append(f"겹치는 경로 점 ({p['x']:.2f}, {p['y']:.2f}) 제거")
            continue
        cleaned.append(p)
    pts[:] = cleaned
    if len(pts) < 2:  # 점이 하나밖에 없으면 임의 방향으로 길 생성
        ang = rng.uniform(0, 2 * math.pi)
        pts.append({"x": _clamp(pts[0]["x"] + 0.6 * math.cos(ang), MAP_MIN, MAP_MAX),
                    "y": _clamp(pts[0]["y"] + 0.6 * math.sin(ang), MAP_MIN, MAP_MAX)})
        notes.append("경로 점이 부족해 끝점 생성")
    while len(pts) < 3:
        i = max(range(len(pts) - 1), key=lambda k: _dist(pts[k], pts[k + 1]))
        mid = {"x": round((pts[i]["x"] + pts[i + 1]["x"]) / 2, 3), "y": round((pts[i]["y"] + pts[i + 1]["y"]) / 2, 3)}
        pts.insert(i + 1, mid)
        notes.append("경로 중간점 추가")

    if _push_end_away(pts, rng):
        notes.append(f"spawn과 goal이 너무 가까워 길의 끝점을 {MIN_SPAWN_GOAL} 이상 떨어진 곳으로 옮김")
        # 끝점을 옮기면서 생긴 마지막 구간이 너무 길면 중간점 추가
        if _dist(pts[-2], pts[-1]) > 0.35 and len(pts) < 10:
            pts.insert(len(pts) - 1, {"x": round((pts[-2]["x"] + pts[-1]["x"]) / 2, 3),
                                      "y": round((pts[-2]["y"] + pts[-1]["y"]) / 2, 3)})

    # 길이 스스로 겹치지 않게 (양 끝점은 고정)
    notes += untangle_path(pts)

    for a in d["areas"]:
        a["normalized_radius"] = round(_clamp(a["normalized_radius"], R_MIN, R_MAX), 3)
        a["detail_density"] = round(_clamp(a["detail_density"], 0.0, 1.0), 3)

    spawns = [a for a in d["areas"] if a["area_type"] == "spawn"]
    goals = [a for a in d["areas"] if a["area_type"] == "goal"]
    combats = [a for a in d["areas"] if a["area_type"] == "combat"]

    # spawn / goal: 정확히 1개, 길의 양 끝에 붙임
    spawn = spawns[0] if spawns else {"area_type": "spawn", "normalized_radius": 0.05, "detail_density": 0.2,
                                      "normalized_center": dict(pts[0])}
    goal = goals[0] if goals else {"area_type": "goal", "normalized_radius": 0.06, "detail_density": 0.4,
                                   "normalized_center": dict(pts[-1])}
    if len(spawns) != 1 or len(goals) != 1:
        notes.append(f"spawn {len(spawns)}개, goal {len(goals)}개 → 각 1개로 정리")
    # spawn/goal은 항상 길의 양 끝점에 정확히 붙인다 (눈에 띄게 옮긴 경우만 알림)
    if _dist(spawn["normalized_center"], pts[0]) > 0.01:
        notes.append("spawn을 길의 시작점으로 이동")
    if _dist(goal["normalized_center"], pts[-1]) > 0.01:
        notes.append("goal을 길의 끝점으로 이동")
    spawn["normalized_center"] = {"x": pts[0]["x"], "y": pts[0]["y"]}
    goal["normalized_center"] = {"x": pts[-1]["x"], "y": pts[-1]["y"]}

    dangers = [a for a in d["areas"] if a["area_type"] == "danger"]

    # 길에서 너무 먼 구역은 허용 거리 안쪽으로 당김 (방향은 유지)
    def pull_near(a):
        c, lim = a["normalized_center"], a["normalized_radius"] + gap
        dd = dist_to_path(c, pts)
        if dd <= lim + 1e-4:
            return False
        q = closest_on_path(c, pts)
        k = (lim * 0.97) / dd
        a["normalized_center"] = {"x": round(q["x"] + (c["x"] - q["x"]) * k, 3),
                                  "y": round(q["y"] + (c["y"] - q["y"]) * k, 3)}
        return True

    if sum(pull_near(a) for a in combats):
        notes.append("길에서 너무 먼 전투 영역을 허용 거리 안으로 당김")
    if sum(pull_near(a) for a in dangers):
        notes.append("길에서 너무 먼 위험 구역을 허용 거리 안으로 당김")

    # 개수 맞추기: 기존 구역은 살리고, 부족하면 빈 구간에 랜덤 추가, 많으면 제거
    def fit_count(zones, want, kind, label, others):
        if want is None:
            return zones
        want = max(0, int(want))
        zones.sort(key=lambda a: progress_of(a["normalized_center"], pts))
        if len(zones) > want:
            notes.append(f"{label} {len(zones)}개 → {want}개로 줄임")
            return zones[:want]
        if len(zones) < want:
            notes.append(f"{label} {len(zones)}개 → {want}개로 늘림 (빈 구간에 랜덤 배치)")
            used = [progress_of(a["normalized_center"], pts) for a in zones + others]
            r = sum(a["normalized_radius"] for a in zones) / len(zones) if zones else round(rng.uniform(0.05, 0.08), 3)
            dd = sum(a["detail_density"] for a in zones) / len(zones) if zones else round(rng.uniform(0.4, 0.6), 2)
            while len(zones) < want:
                spacing = 0.6 / (len(used) + 2)
                for _ in range(50):
                    t = rng.uniform(0.18, 0.85)
                    if all(abs(t - u) > spacing for u in used):
                        break
                used.append(t)
                nr = round(_clamp(r * rng.uniform(0.85, 1.15), R_MIN, R_MAX), 3)
                off = rng.uniform(-(nr + gap), nr + gap) * 0.9 if gap > 0 else 0.0
                zones.append({"area_type": kind, "normalized_center": place_on_path(pts, t, off),
                              "normalized_radius": nr,
                              "detail_density": round(_clamp(dd + rng.uniform(-0.1, 0.1), 0, 1), 2)})
        return zones

    want_d = d.pop("danger_count", None)
    combats = fit_count(combats, d.pop("combat_count", None), "combat", "전투", dangers)
    dangers = fit_count(dangers, None if want_d is None else min(int(want_d), DANGER_MAX), "danger", "위험 구역", combats)
    zones = sorted(combats + dangers, key=lambda a: progress_of(a["normalized_center"], pts))

    # 겹침 해소: 전투·위험 구역은 서로 겹치지 않고, spawn·goal과도 겹치지 않는다.
    # 먼저 길을 따라 밀어내 보고, 안 되면 크기를 줄인다.
    def conflict():
        for i, a in enumerate(zones):
            for b in zones[i + 1:]:
                if _overlap(a, b):
                    return "zone", a, b
        for z in zones:
            if _overlap(spawn, z):
                return "spawn", spawn, z
            if _overlap(z, goal):
                return "goal", z, goal
        return None

    def slide(z, dt):
        t, off = path_coords(z["normalized_center"], pts)
        z["normalized_center"] = place_on_path(pts, _clamp(t + dt, 0.06, 0.94), off)

    if zones:
        total = sum(_seg_lengths(pts)) or 1.0
        changed = False
        for it in range(120):
            c = conflict()
            if c is None:
                break
            changed = True
            kind, a, b = c
            ta, tb = progress_of(a["normalized_center"], pts), progress_of(b["normalized_center"], pts)
            if kind == "spawn" and it < 60 and tb <= 0.9:
                slide(b, 0.03)
            elif kind == "goal" and it < 60 and ta >= 0.1:
                slide(a, -0.03)
            elif kind == "zone" and it < 60 and tb <= 0.9:
                slide(b, 0.03)
            elif kind == "zone" and it < 60 and ta >= 0.1:
                slide(a, -0.03)
            else:
                for z in (a, b):
                    if z["area_type"] in ZONE_TYPES:
                        z["normalized_radius"] = round(max(R_MIN, z["normalized_radius"] * 0.85), 3)
        # 그래도 겹치면: 길을 따라 고르게 다시 펼치고, 간격에 맞게 크기 제한
        if conflict():
            n = len(zones)
            cap = max(R_MIN, 0.45 * (0.7 * total / n))
            for k, z in enumerate(zones):
                off = path_coords(z["normalized_center"], pts)[1] * 0.5
                z["normalized_center"] = place_on_path(pts, 0.15 + 0.73 * (k + 0.5) / n, off)
                z["normalized_radius"] = round(_clamp(min(z["normalized_radius"], cap), R_MIN, R_MAX), 3)
            while conflict() and any(z["normalized_radius"] > R_MIN for z in zones):
                for z in zones:
                    z["normalized_radius"] = round(max(R_MIN, z["normalized_radius"] * 0.9), 3)
        # 마지막 수단: 아직 겹치는 구역은 길을 따라 빈 자리를 찾아 옮긴다 (없으면 가장 작게 줄여서 다시 찾음)
        def clear(z):
            if any(_overlap(z, o) for o in zones if o is not z):
                return False
            return not (_overlap(spawn, z) or _overlap(z, goal))

        def relocate(z):
            keep, r = z["normalized_center"], z["normalized_radius"]
            for off in (0.0, r + gap * 0.5, -(r + gap * 0.5)):
                for k in range(21):
                    c_ = place_on_path(pts, 0.1 + 0.04 * k, off)
                    if not (MAP_MIN <= c_["x"] <= MAP_MAX and MAP_MIN <= c_["y"] <= MAP_MAX):
                        continue
                    z["normalized_center"] = c_
                    if dist_to_path(c_, pts) <= r + gap and clear(z):
                        return True
            z["normalized_center"] = keep
            return False

        for _round in range(3):
            for z in zones:  # 크기를 줄였으면 허용 거리도 줄었으니 다시 확인
                pull_near(z)
            if conflict() is None:
                break
            for _ in range(2 * len(zones)):
                c = conflict()
                if c is None:
                    break
                kind, a, b = c
                z = a if kind == "goal" else b
                if not relocate(z):
                    z["normalized_radius"] = R_MIN
                    relocate(z)
        if changed:
            notes.append("겹치는 전투·위험 구역을 떼어놓거나 크기를 줄임")
        zones.sort(key=lambda a: progress_of(a["normalized_center"], pts))

    d["areas"] = [spawn] + zones + [goal]
    return notes

# ================================================================ 갈림길 (메인 길이 꺾이는 지점에서 갈라짐)
# 두 종류가 있다.
#   shortcut : 꺾이는 지점에서 갈라져 다른 꺾이는 지점에서 메인 길에 다시 합류 (첫 점과 끝 점이 모두 메인 길의 점)
#   branch   : 꺾이는 지점에서 갈라져 막다른 곳에서 끝남 (첫 점만 메인 길의 점)
BRANCH_MIN_ANGLE = 32      # 갈라지거나 합류하는 지점에서 메인 길과 이 각도 이상 벌어져야 겹쳐 보이지 않는다
BRANCH_CLEAR = 0.06        # 갈림길의 중간 부분이 메인 길에서 떨어져 있어야 하는 최소 거리 (사이 공간이 보이도록)
BRANCH_MODES = {"다시 합류": "rejoin", "막다른 길": "deadend", "섞어서": "mix"}


def _branch_conflict(bp, i, pts, others, j=None):
    """갈림길(bp)이 메인 길이나 다른 갈림길과 겹치는지. i는 시작 지점, j는 합류 지점(없으면 막다른 길)의 메인 길 점 번호."""
    nseg = len(bp) - 1
    for k in range(len(pts) - 1):
        for s in range(nseg):
            touch = False
            if s == 0 and k in (i - 1, i):                   # 시작 지점에서 맞닿는 구간: 간격 대신 벌어진 각도로 판단
                touch = True
                other = pts[k] if k == i - 1 else pts[k + 1]
                if _turn_angle(other, bp[0], bp[1]) < BRANCH_MIN_ANGLE:
                    return True
            if j is not None and s == nseg - 1 and k in (j - 1, j):   # 합류 지점에서 맞닿는 구간
                touch = True
                other = pts[k] if k == j - 1 else pts[k + 1]
                if _turn_angle(other, bp[-1], bp[-2]) < BRANCH_MIN_ANGLE:
                    return True
            if not touch and _seg_seg_dist(bp[s], bp[s + 1], pts[k], pts[k + 1]) < MIN_PATH_GAP:
                return True
    for o in others:
        op = o["normalized_points"]
        for t in range(len(op) - 1):
            for s in range(nseg):
                if _seg_seg_dist(bp[s], bp[s + 1], op[t], op[t + 1]) < MIN_PATH_GAP:
                    return True
    return False


def _covered(d, q):
    """점 q가 어떤 구역 안에 있는지."""
    return any(_dist(ar["normalized_center"], q) <= ar["normalized_radius"] for ar in d["areas"])


def _branch_blocked(d, bp, joints):
    """갈림길이 구역을 뚫고 지나가는지. 갈라지는 지점이나 합류 지점을 덮고 있는 구역은 예외."""
    for ar in d["areas"]:
        cen, r = ar["normalized_center"], ar["normalized_radius"]
        if any(_dist(cen, q) <= r for q in joints):
            continue
        if min(_dist(cen, _closest_on_seg(cen, bp[s], bp[s + 1])[0]) for s in range(len(bp) - 1)) < r + 0.02:
            return True
    return False


def _in_map(q):
    return MAP_MIN <= q["x"] <= MAP_MAX and MAP_MIN <= q["y"] <= MAP_MAX


def _joint_index(pts, q):
    """q가 메인 길의 안쪽 점(시작·끝 제외)과 일치하면 그 번호, 아니면 None."""
    j = min(range(len(pts)), key=lambda i: _dist(pts[i], q))
    return j if _dist(pts[j], q) <= 0.01 and 0 < j < len(pts) - 1 else None


def _branch_errors(d):
    errs = []
    branches = d.get("branch_paths") or []
    pts = d["main_path"]["normalized_points"]
    for n, b in enumerate(branches):
        bp = b["normalized_points"]
        if len(bp) < 2:
            errs.append("갈림길 점이 2개 미만")
            continue
        i = _joint_index(pts, bp[0])
        if i is None:
            errs.append("갈림길이 메인 길의 꺾이는 지점에서 시작하지 않음")
            continue
        j = _joint_index(pts, bp[-1])
        if b.get("path_type") == "shortcut" and (j is None or j == i):
            errs.append("합류하는 갈림길이 메인 길의 꺾이는 지점에서 끝나지 않음")
            continue
        if any(not _in_map(q) for q in bp):
            errs.append("갈림길이 맵 밖으로 나감")
        if _branch_conflict(bp, i, pts, branches[:n], j if b.get("path_type") == "shortcut" else None):
            errs.append("갈림길이 다른 길과 겹침")
    return errs


def _make_deadend(d, rng, pts, used, branches):
    """꺾이는 지점에서 바깥쪽으로 뻗는 막다른 갈림길. 구역에 덮이지 않은 지점, 많이 꺾인 지점부터 시도한다."""
    cands = sorted((_covered(d, pts[i]), _turn_angle(pts[i - 1], pts[i], pts[i + 1]) + rng.uniform(0, 20), i)
                   for i in range(1, len(pts) - 1) if i not in used and 0.08 <= progress_of(pts[i], pts) <= 0.92)
    for _, _, i in cands:
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        u1 = (b["x"] - a["x"], b["y"] - a["y"]); n1 = math.hypot(*u1) or 1.0
        u2 = (c["x"] - b["x"], c["y"] - b["y"]); n2 = math.hypot(*u2) or 1.0
        ox, oy = u1[0] / n1 - u2[0] / n2, u1[1] / n1 - u2[1] / n2        # 꺾이는 바깥쪽 방향
        if math.hypot(ox, oy) < 0.25:                                   # 거의 직선인 점이면 옆으로
            side = rng.choice([-1, 1])
            ox, oy = -u1[1] / n1 * side, u1[0] / n1 * side
        base = math.atan2(oy, ox)
        for _ in range(40):
            ang = base + math.radians(rng.uniform(-30, 30))
            L = rng.uniform(*BRANCH_LEN)
            bend = math.radians(rng.uniform(-25, 25))
            mid = {"x": round(b["x"] + 0.5 * L * math.cos(ang), 3), "y": round(b["y"] + 0.5 * L * math.sin(ang), 3)}
            end = {"x": round(mid["x"] + 0.5 * L * math.cos(ang + bend), 3), "y": round(mid["y"] + 0.5 * L * math.sin(ang + bend), 3)}
            bp = [{"x": b["x"], "y": b["y"]}, mid, end]
            if not (_in_map(mid) and _in_map(end)) or dist_to_path(end, pts) < BRANCH_CLEAR + 0.02:
                continue
            if _branch_conflict(bp, i, pts, branches) or _branch_blocked(d, bp, [b]):
                continue
            used.add(i)
            return {"path_type": "branch", "normalized_points": bp}
    return None


def _arc(P, Q, h):
    """P에서 Q까지, 가운데가 옆으로 h만큼 휘어진 부드러운 길 (h=0이면 곧은 길)."""
    L = _dist(P, Q)
    ux, uy = (Q["x"] - P["x"]) / L, (Q["y"] - P["y"]) / L
    n_mid = 0 if h == 0 else (1 if L < 0.2 else 2 if L < 0.38 else 3)
    out = [{"x": P["x"], "y": P["y"]}]
    for k in range(1, n_mid + 1):
        t = k / (n_mid + 1)
        off = 4 * h * t * (1 - t)
        out.append({"x": round(P["x"] + ux * L * t - uy * off, 3), "y": round(P["y"] + uy * L * t + ux * off, 3)})
    return out + [{"x": Q["x"], "y": Q["y"]}]


def _make_rejoin(d, rng, pts, used, branches):
    """꺾이는 지점 i에서 갈라져 다른 꺾이는 지점 j에서 메인 길에 다시 합류하는 길.
    모서리를 곧게 가로지르는 길을 먼저 시도하고, 안 되면 메인 길의 반대쪽으로 휘어 돌아가는 길을 시도한다.
    구역에 덮이지 않은 지점끼리, 한 굽이를 건너뛰는 연결을 우선한다."""
    last = len(pts) - 2
    pairs = [(i, j) for i in range(1, last + 1) for j in range(i + 1, min(i + 3, last) + 1)
             if i not in used and j not in used]
    pairs.sort(key=lambda ij: (_covered(d, pts[ij[0]]) + _covered(d, pts[ij[1]]), abs((ij[1] - ij[0]) - 2), rng.random()))
    for i, j in pairs:
        P, Q = pts[i], pts[j]
        L = _dist(P, Q)
        if L < 0.12:
            continue
        ux, uy = (Q["x"] - P["x"]) / L, (Q["y"] - P["y"]) / L
        # 사이에 있는 메인 길 점들이 어느 쪽에 있는지 (그 반대쪽으로 휘어야 메인 길과 엇갈리지 않는다)
        side = sum(ux * (pts[k]["y"] - P["y"]) - uy * (pts[k]["x"] - P["x"]) for k in range(i + 1, j))
        far = -1 if side > 0 else 1
        amps = [a_ * rng.uniform(0.9, 1.15) for a_ in (0.08, 0.12, 0.17, 0.22, 0.28) if a_ <= 0.7 * L]
        if j - i >= 2:
            shapes = [0.0] + [far * a_ for a_ in amps] + [-far * a_ for a_ in amps]    # 반대쪽이 막히면 같은 쪽으로 크게
        else:
            first = rng.choice([1, -1])
            shapes = [sg * a_ for a_ in amps for sg in (first, -first)]
        for h in shapes:
            bp = _arc(P, Q, h)
            inner = bp[1:-1] or [{"x": (P["x"] + Q["x"]) / 2, "y": (P["y"] + Q["y"]) / 2}]
            if any(not _in_map(q) for q in inner) or any(dist_to_path(q, pts) < BRANCH_CLEAR for q in inner):
                continue
            if _branch_conflict(bp, i, pts, branches, j) or _branch_blocked(d, bp, [P, Q]):
                continue
            used.update((i, j))
            return {"path_type": "shortcut", "normalized_points": bp}
    return None


def _add_branches_once(d, rng, count, mode="rejoin"):
    """메인 길이 꺾이는 지점에서 갈림길을 count개 만든다.
    mode: "rejoin" 메인 길에 다시 합류 / "deadend" 막다른 길 / "mix" 번갈아. 만들 수 없으면 다른 종류로 대신한다.
    갈림길은 전투·위험 구역과 무관하게 길 모양만 보고 만든다 (구역을 뚫고 지나가지만 않게 한다)."""
    d.pop("branch_paths", None)
    count = int(_clamp(count or 0, 0, BRANCH_MAX))
    if count == 0:
        return []
    pts = d["main_path"]["normalized_points"]
    width = max(W_MIN, round(d["main_path"]["path_width"] * 0.6 / 10) * 10)
    makers = {"rejoin": _make_rejoin, "deadend": _make_deadend}
    branches, used = [], set()
    for n in range(count):
        want = "rejoin" if mode == "rejoin" or (mode == "mix" and n % 2 == 0) else "deadend"
        other = "deadend" if want == "rejoin" else "rejoin"
        b = makers[want](d, rng, pts, used, branches) or makers[other](d, rng, pts, used, branches)
        if b is None:
            break
        branches.append({"path_type": b["path_type"], "path_width": width, "normalized_points": b["normalized_points"]})
    if branches:
        d["branch_paths"] = branches
    n_join = sum(1 for b in branches if b["path_type"] == "shortcut")
    note = f"갈림길 {len(branches)}개를 길이 꺾이는 지점에 생성 (메인 길에 다시 합류 {n_join}개, 막다른 길 {len(branches) - n_join}개)"
    if len(branches) < count:
        note += f" · 요청 {count}개, 놓을 자리가 부족함"
    return [note]


def _insert_mid(d, min_seg=0.2):
    """메인 길에서 가장 긴 구간의 가운데에 점을 하나 넣는다. 일직선 위라 길 모양은 그대로다."""
    pts = d["main_path"]["normalized_points"]
    if len(pts) >= 10:
        return False
    k = max(range(len(pts) - 1), key=lambda i: _dist(pts[i], pts[i + 1]))
    if _dist(pts[k], pts[k + 1]) < min_seg:
        return False
    pts.insert(k + 1, {"x": (pts[k]["x"] + pts[k + 1]["x"]) / 2, "y": (pts[k]["y"] + pts[k + 1]["y"]) / 2})
    return True


def add_branches(d, rng, count, mode="rejoin"):
    """갈림길을 count개 만든다. 놓을 자리가 모자라면 메인 길의 곧은 구간에 점을 하나씩 넣으며 다시 시도한다.
    갈림길은 메인 길의 꺾이는 지점에서만 시작하므로, 점이 적은 곧은 길에서는 자리가 원래 부족하다."""
    state, added = rng.getstate(), 0
    while True:
        trial = copy.deepcopy(d)
        rng.setstate(state)
        notes = _add_branches_once(trial, rng, count, mode)
        done = len(trial.get("branch_paths") or []) >= min(int(count or 0), BRANCH_MAX)
        if done or added >= 8 or not _insert_mid(d):
            break
        added += 1
    d.clear()
    d.update(trial)
    if added:
        notes = notes + [f"갈림길 자리를 만들려고 메인 길의 곧은 구간에 점 {added}개 추가 (길 모양은 그대로)"]
    return notes


# ================================================================ 전투 위치 랜덤 (길 위 / 길 옆)
def scatter_combats(d, rng, gap=COMBAT_GAP_MAX):
    """전투·위험 구역을 길 위에 걸칠지 길 옆으로 뺄지 랜덤으로 정한다. 길을 따라가는 위치(진행도)는 유지."""
    pts = d["main_path"]["normalized_points"]
    combats = [a for a in d["areas"] if a["area_type"] in ZONE_TYPES]
    if not combats:
        return []
    ratio = rng.uniform(*OFF_PATH_RATIO)
    n_off = 0
    for a in combats:
        t, _ = path_coords(a["normalized_center"], pts)
        r = a["normalized_radius"]
        side = rng.choice((-1, 1))
        if rng.random() < ratio:
            # 길 옆: 원 가장자리와 길 사이 간격을 0.01 ~ gap 사이에서 랜덤
            off = side * (r + rng.uniform(0.01, gap * 0.95))
            n_off += 1
        else:
            # 길 위: 원이 길을 덮되 중심은 조금 흔들림
            off = side * rng.uniform(0, 0.5 * r)
        a["normalized_center"] = place_on_path(pts, t, off)
    return [f"전투·위험 구역 {len(combats)}개 중 {n_off}개를 길 옆으로 배치 (이번 맵 길 옆 비율 {ratio:.0%})"]


# ================================================================ 학습 버전 형식 (모델이 갈림길 좌표까지 직접 출력)
def _branch_seed(seed):
    return random.Random(int(seed) * 7919 + 13)          # 갈림길은 seed가 같으면 같은 자리에 생기도록 따로 둔다


SCHEMA_FULL = {
    "type": "object",
    "properties": {                                       # 적는 순서: 메인 길 → 구역(전투·위험 구역) → 갈림길 (앞의 것을 보고 뒤의 것을 정한다)
        "theme": SCHEMA["properties"]["theme"],
        "base_environment": SCHEMA["properties"]["base_environment"],
        "main_path": SCHEMA["properties"]["main_path"],
        "combat_count": {"type": "integer"},
        "danger_count": {"type": "integer"},
        "areas": SCHEMA["properties"]["areas"],
        "branch_count": {"type": "integer"},
        "branch_paths": {
            "type": "array", "maxItems": BRANCH_MAX,
            "items": {
                "type": "object",
                "properties": {
                    "path_type": {"type": "string", "enum": ["shortcut", "branch"]},
                    "path_width": {"type": "number"},
                    "normalized_points": {"type": "array", "items": POINT, "minItems": 2, "maxItems": 6},
                },
                "required": ["path_type", "path_width", "normalized_points"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["theme", "base_environment", "main_path", "combat_count", "danger_count", "areas", "branch_count", "branch_paths"],
    "additionalProperties": False,
}

BRANCH_RULE_FULL = f"""- branch_count에는 갈림길(샛길, 갈래길) 개수를 적는다. 사용자가 갈림길을 말하면 그 개수(개수 없이 말하면 1, 최대 {BRANCH_MAX}),
  언급이 없으면 0.
- branch_paths에는 갈림길을 정확히 branch_count개 적는다 (areas를 다 적은 뒤에 적는다).
  · 모든 갈림길의 첫 점은 main_path의 안쪽 점(첫 점과 마지막 점 제외) 중 하나와 좌표가 정확히 같다. 길이 꺾이는 지점에서 갈라진다.
  · path_type "shortcut"은 마지막 점도 main_path의 다른 안쪽 점과 좌표가 같아서 메인 길에 다시 합류한다. 기본은 shortcut이다.
    "branch"는 메인 길에서 벗어나 막다른 곳에서 끝난다. 합류할 지점이 마땅치 않을 때만 쓴다.
  · 갈림길은 메인 길, 다른 갈림길과 {MIN_PATH_GAP} 이상 떨어진다(갈라지는 지점과 합류 지점 제외).
    그 지점에서는 메인 길과 {BRANCH_MIN_ANGLE}도 이상 벌어지고, 가운데 부분은 메인 길에서 {BRANCH_CLEAR} 이상 떨어진다.
  · 갈림길은 spawn·goal·전투·위험 구역을 뚫고 지나가지 않는다. 꺾이는 지점 하나에는 갈림길을 하나만 붙인다.
  · path_width는 메인 길의 60% 정도, 점은 2~5개."""


def to_model_format(d):
    """최종 JSON → 학습 버전 모델의 출력 형식. 개수 필드를 붙이고 갈림길을 항상 배열로 적는다 (값은 그대로)."""
    return {
        "theme": d["theme"], "base_environment": d["base_environment"], "main_path": d["main_path"],
        "combat_count": sum(1 for a in d["areas"] if a["area_type"] == "combat"),
        "danger_count": sum(1 for a in d["areas"] if a["area_type"] == "danger"),
        "areas": list(d["areas"]),
        "branch_count": len(d.get("branch_paths") or []),
        "branch_paths": list(d.get("branch_paths") or []),
    }


def finalize(m):
    """학습 버전 모델의 출력 → 최종 JSON. 형식만 바꾼다: 개수 필드를 빼고, 갈림길이 없으면 키를 뺀다 (값은 건드리지 않는다)."""
    d = {"theme": m["theme"], "base_environment": m["base_environment"], "main_path": m["main_path"],
         "areas": list(m.get("areas") or [])}
    if m.get("branch_paths"):
        d["branch_paths"] = m["branch_paths"]
    return d


def round_final(d):
    """최종 JSON의 갈림길 좌표를 소수 둘째 자리로 맞춘다 (학습 정답과 예시의 자릿수 통일용)."""
    for b in d.get("branch_paths") or []:
        b["normalized_points"] = [{"x": round(q["x"], 2), "y": round(q["y"], 2)} for q in b["normalized_points"]]
    return d


def _full_example(ex):
    """기존 예시에 갈림길을 붙여 학습 버전 형식의 예시로 만든다. 규칙을 지키는 결과가 나오는 seed를 찾아 쓴다."""
    want = ex.get("branch_count", 0)
    for seed in range(200):
        d = {k: copy.deepcopy(v) for k, v in ex.items() if not k.endswith("_count")}
        add_branches(d, _branch_seed(seed), want)
        round_final(d)
        if len(d.get("branch_paths") or []) == want and not validate(d):
            return to_model_format(d)
    return to_model_format({k: copy.deepcopy(v) for k, v in ex.items() if not k.endswith("_count")})


EXAMPLES_FULL = [_full_example(e) for e in EXAMPLES]


def _branch_want(data, branch_opt):
    """갈림길 개수: 화면에서 숫자를 고르면 그 값, 아니면 모델이 적은 branch_count."""
    model = data.pop("branch_count", 0)
    return int(branch_opt) if str(branch_opt).isdigit() else model


def _fix_full(m, seed, gap, branch_opt, mode):
    """학습 버전 출력의 보정. 메인 길과 구역은 평소처럼 보정하고, 모델이 만든 갈림길은 규칙에 맞으면 그대로 쓴다.
    규칙이나 개수에 맞지 않으면 갈림길만 코드가 다시 만든다. (최종 데이터, 보정 내역)을 돌려준다."""
    data = copy.deepcopy(m)
    model_branches = (data.pop("branch_paths", None) or [])[:BRANCH_MAX]
    want_b = _branch_want(data, branch_opt)
    fixes = auto_fix(data, random.Random(seed), gap)      # 구역 좌우 랜덤 배치는 하지 않는다 (모델이 정한 위치를 존중)
    trial = dict(data)
    if model_branches:
        trial["branch_paths"] = model_branches
    problems = _branch_errors(trial)
    if len(model_branches) != want_b:
        problems.append(f"갈림길 개수 {len(model_branches)}개 (필요 {want_b}개)")
    if not problems:
        if model_branches:
            fixes.append(f"모델이 만든 갈림길 {len(model_branches)}개를 그대로 사용")
        return trial, fixes
    fixes.append("모델이 만든 갈림길을 코드가 다시 생성 (" + ", ".join(sorted(set(problems))) + ")")
    fixes += add_branches(data, _branch_seed(seed), want_b, mode)
    return data, fixes


def fix_code(data, seed, gap, branch_opt="모델이 정함", mode="rejoin", scatter=True):
    """기본 버전 출력의 후처리: 보정 → 전투 좌우 배치 → 재보정 → 갈림길과 위험 구역 생성. data를 직접 고치고 보정 내역을 돌려준다."""
    want_b = _branch_want(data, branch_opt)
    rng = random.Random(seed)
    fixes = auto_fix(data, rng, gap)
    if scatter:
        fixes += scatter_combats(data, rng, gap)
        fixes += auto_fix(data, rng, gap)
    fixes += add_branches(data, _branch_seed(seed), want_b, mode)
    return fixes


# ================================================================ 코드 변주 (규칙은 지키고 모양만 흔들기)
def vary(d, rng, strength, gap=COMBAT_GAP_MAX):
    d = copy.deepcopy(d)
    d.pop("branch_paths", None)                           # 길이 바뀌므로 갈림길은 버린다 (핸들러가 같은 개수로 다시 만든다)
    pts = d["main_path"]["normalized_points"]
    combats = [a for a in d["areas"] if a["area_type"] in ZONE_TYPES]
    prog = [path_coords(a["normalized_center"], pts) for a in combats]

    s = 0.08 * strength
    for p in pts:
        p["x"] = round(_clamp(p["x"] + rng.uniform(-s, s), MAP_MIN, MAP_MAX), 3)
        p["y"] = round(_clamp(p["y"] + rng.uniform(-s, s), MAP_MIN, MAP_MAX), 3)

    for a, (t, off) in zip(combats, prog):
        a["normalized_radius"] = round(_clamp(a["normalized_radius"] * rng.uniform(1 - 0.2 * strength, 1 + 0.2 * strength), R_MIN, R_MAX), 3)
        lim = a["normalized_radius"] + gap
        off = _clamp(off + rng.uniform(-0.05, 0.05) * strength, -lim * 0.95, lim * 0.95)
        a["normalized_center"] = place_on_path(pts, _clamp(t + rng.uniform(-0.08, 0.08) * strength, 0.15, 0.88), off)
        a["detail_density"] = round(_clamp(a["detail_density"] + rng.uniform(-0.1, 0.1) * strength, 0, 1), 2)

    for a in d["areas"]:
        if a["area_type"] == "spawn":
            a["normalized_center"] = dict(pts[0])
        elif a["area_type"] == "goal":
            a["normalized_center"] = dict(pts[-1])

    env = d["base_environment"]
    for k in env:
        env[k] = round(_clamp(env[k] + rng.uniform(-0.06, 0.06) * strength, 0, 1), 2)
    d["main_path"]["path_width"] = round(_clamp(d["main_path"]["path_width"] * rng.uniform(1 - 0.15 * strength, 1 + 0.15 * strength), W_MIN, W_MAX))
    return d

# ================================================================ 출력 형식 버전 (v1 기존 이름 / v2 일반화된 이름)
# 내부 처리와 모델 출력은 항상 v1로 하고, 밖으로 내보낼 때만 원하는 버전으로 바꾼다. 값은 그대로이고 이름만 다르다.
#   v1: 지금까지 쓰던 형식 (tree_density / rock_density / grass_density, 갈림길 path_type은 shortcut / branch)
#   v2: 테마가 바뀌어 나무·바위·풀이 다른 에셋이 되어도 어색하지 않은 이름을 쓰고,
#       갈림길 종류를 실제 길이에 따라 shortcut(메인 길보다 짧음) / detour(같거나 김) / dead_end(막다른 길)로 나눈다.
V2_ENV_KEYS = {                                # v1 이름 → v2 이름. v2 이름을 바꾸고 싶으면 여기만 고치면 된다
    "tree_density": "large_prop_density",      # 테마의 큰 오브젝트 (숲: 나무, 사막: 선인장·고목, 설원: 침엽수)
    "rock_density": "obstacle_density",        # 장애물 (바위, 얼음덩이, 잔해)
    "grass_density": "ground_cover_density",   # 바닥을 덮는 것 (풀, 마른 덤불, 눈더미)
}
FORMAT_CHOICES = {"v1 (기존 이름)": 1, "v2 (일반화된 이름)": 2}


def branch_length_ratio(d, b):
    """다시 합류하는 갈림길의 길이 ÷ 같은 구간의 메인 길 길이 (1보다 작으면 실제 지름길). 막다른 길이면 None."""
    pts, bp = d["main_path"]["normalized_points"], b["normalized_points"]
    if b.get("path_type") in ("branch", "dead_end"):
        return None
    i, j = _joint_index(pts, bp[0]), _joint_index(pts, bp[-1])
    if i is None or j is None or i == j:
        return None
    main = sum(_dist(pts[k], pts[k + 1]) for k in range(min(i, j), max(i, j)))
    own = sum(_dist(bp[k], bp[k + 1]) for k in range(len(bp) - 1))
    return own / main if main > 0 else None


def to_v2(d):
    """v1 최종 JSON → v2. 이름만 바꾸고, 갈림길에는 실제 길이를 비교한 종류와 길이 비율을 적는다."""
    out = {"format_version": 2, "theme": d["theme"],
           "base_environment": {V2_ENV_KEYS.get(k, k): v for k, v in d["base_environment"].items()},
           "main_path": d["main_path"], "areas": d["areas"]}
    branches = []
    for b in d.get("branch_paths") or []:
        ratio = branch_length_ratio(d, b)
        nb = {"path_type": "dead_end" if ratio is None else ("shortcut" if ratio < 1.0 else "detour"),
              "path_width": b["path_width"], "normalized_points": b["normalized_points"]}
        if ratio is not None:
            nb["length_ratio"] = round(ratio, 2)
        branches.append(nb)
    if branches:
        out["branch_paths"] = branches
    return out


def to_v1(d):
    """v2 → v1. 이름을 되돌린다 (shortcut·detour는 v1의 shortcut, dead_end는 v1의 branch)."""
    back = {v: k for k, v in V2_ENV_KEYS.items()}
    out = {"theme": d["theme"], "base_environment": {back.get(k, k): v for k, v in d["base_environment"].items()},
           "main_path": d["main_path"], "areas": d["areas"]}
    branches = [{"path_type": "branch" if b["path_type"] == "dead_end" else "shortcut",
                 "path_width": b["path_width"], "normalized_points": b["normalized_points"]}
                for b in d.get("branch_paths") or []]
    if branches:
        out["branch_paths"] = branches
    return out


def export_format(d, version=1):
    """내보낼 형식으로 바꾼다. version이 2가 아니면 그대로(v1)."""
    return to_v2(d) if int(version) == 2 else d


# ================================================================ LLM 호출
def ask(messages, temperature, seed, full=False):
    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        seed=seed,
        max_tokens=2400 if full else 1800,
        response_format={"type": "json_schema", "json_schema": {"name": "level_layout_full" if full else "level_layout",
                                                                "schema": SCHEMA_FULL if full else SCHEMA}},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return json.loads(resp.choices[0].message.content)


def build_request(answers):
    lines = ["아래 질문과 답변을 바탕으로 레벨 레이아웃 JSON을 만들어라.\n"]
    for (q, _, fields, hint), a in zip(QUESTIONS, answers):
        lines.append(f"[질문] {q}")
        lines.append(f"[관련 필드] {fields}")
        lines.append(f"[답변] {a if a else '(답변 없음) ' + hint}\n")
    return "\n".join(lines)


def log(event, state, **extra):
    record = {"time": datetime.now().isoformat(timespec="seconds"), "session": state["session"],
              "model": MODEL, "event": event, "answers": state["answers"], "seed": state["seed"], **extra}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

# ================================================================ 미리보기
AREA_COLORS = {"spawn": "#2e86de", "combat": "#e74c3c", "danger": "#8e44ad", "goal": "#27ae60"}
THEME_BG = {"forest": "#e8f3e0", "grassland": "#f1f7d9", "desert": "#f7ecd0", "snow": "#eef3f8"}


def draw(d):
    fig = Figure(figsize=(6, 6))
    ax = fig.add_subplot(111)
    ax.set_facecolor(THEME_BG.get(d["theme"], "#f0f0f0"))
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

    pts = d["main_path"]["normalized_points"]
    xs, ys = [p["x"] for p in pts], [p["y"] for p in pts]
    ax.plot(xs, ys, color="#8d6e63", lw=max(2, d["main_path"]["path_width"] / 60), solid_capstyle="round", alpha=0.8)
    ax.plot(xs, ys, "o", color="#4e342e", ms=4)
    for b in d.get("branch_paths") or []:                # 갈림길: 더 가늘고 밝게, 끝은 막다른 길 표시
        bx, by = [q["x"] for q in b["normalized_points"]], [q["y"] for q in b["normalized_points"]]
        ax.plot(bx, by, color="#b08968", lw=max(1.5, b["path_width"] / 60), solid_capstyle="round", alpha=0.85)
        if b.get("path_type") != "shortcut":
            ax.plot(bx[-1], by[-1], "s", color="#7f5539", ms=5)
    for i in range(len(pts) - 1):  # 진행 방향 화살표
        mx, my = (xs[i] + xs[i + 1]) / 2, (ys[i] + ys[i + 1]) / 2
        ax.annotate("", xy=(mx + (xs[i + 1] - xs[i]) * 0.05, my + (ys[i + 1] - ys[i]) * 0.05), xytext=(mx, my),
                    arrowprops=dict(arrowstyle="->", color="#3e2723", lw=1.5))

    for a in d["areas"]:
        c, r = a["normalized_center"], a["normalized_radius"]
        color = AREA_COLORS.get(a["area_type"], "gray")
        if a["area_type"] == "combat" and dist_to_path(c, pts) > 0.005:
            q = closest_on_path(c, pts)
            ax.plot([c["x"], q["x"]], [c["y"], q["y"]], ls="--", color=color, lw=1)
        ax.add_patch(Circle((c["x"], c["y"]), r, color=color, alpha=0.35))
        ax.add_patch(Circle((c["x"], c["y"]), r, fill=False, ec=color, lw=2))
        ax.plot(c["x"], c["y"], "+", color=color, ms=10, mew=2)
        ax.text(c["x"], c["y"] - r - 0.02, a["area_type"], ha="center", va="bottom", fontsize=9, weight="bold")

    env = d["base_environment"]
    ax.set_title(f"{d['theme']}  |  tree {env['tree_density']:.2f}  rock {env['rock_density']:.2f}  "
                 f"grass {env['grass_density']:.2f}  |  width {d['main_path']['path_width']:.0f}", fontsize=9)
    fig.tight_layout()
    return fig

# ================================================================ 화면 갱신
def fix_note(fixes):
    if not fixes:
        return ""
    head = "ℹ️ **참고**" if fixes[0].startswith("자동 보정 꺼짐") else "🔧 **자동 보정**"
    return head + "\n" + "\n".join(f"- {f}" for f in fixes)


def render(state, note=""):
    d = state["data"]
    errs = validate(d, state["gap"])
    check = "✅ **필수 규칙 통과**" if not errs else "⚠️ **검증 경고**\n" + "\n".join(f"- {e}" for e in errs)
    check = f"`seed {state['seed']}`\n\n" + (note + "\n\n" if note else "") + check

    path = os.path.join(tempfile.mkdtemp(), "layout.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    hist = "\n".join(f"{i + 1}. {e}" for i, e in enumerate(state["edits"])) or "_아직 수정 없음_"
    return json.dumps(d, ensure_ascii=False, indent=2), check, draw(d), "**수정 기록**\n" + hist, path, errs


def _new_seed(seed_text):
    s = str(seed_text).strip()
    return int(s) if s.lstrip("-").isdigit() else random.randint(0, 2**31 - 1)


def _commit(state, data, fixes, event, **extra):
    state["data"] = data
    js, check, fig, hist, path, errs = render(state, fix_note(fixes))
    log(event, state, output=data, fixes=fixes, errors=errs, **extra)
    return js, check, fig, hist, path, state


GEN_MODES = {"코드가 생성": "code", "모델이 생성 (학습한 모델용)": "model"}   # 갈림길 좌표를 만드는 주체
DEFAULT_GEN_MODE = next((k for k, v in GEN_MODES.items() if v == os.environ.get("PCG_GEN_MODE", "code")), "코드가 생성")


def _ask_checked(messages, temperature, seed, retries, gap, full=False):
    """모델 출력을 받아 규칙 위반을 확인한다. 위반이 있으면 seed를 바꿔 retries번까지 다시 생성한다.
    (데이터, 보정 전 위반 목록, 재생성 횟수)를 돌려준다. 출력 자체는 고치지 않는다."""
    for k in range(int(retries) + 1):
        data = ask(messages, temperature, seed + k, full)
        errs = validate(finalize(data) if full else {kk: v for kk, v in data.items() if kk != "combat_count"}, gap)
        if not errs:
            break
    return data, errs, k


def _history_json(data, full=False):
    """대화 기록에 남길 JSON (모델이 내는 형식과 같게).
    기본 버전: 코드가 만든 갈림길 좌표는 빼고 갈림길 개수만 branch_count로 적는다.
    학습 버전: 모델의 출력 형식 그대로 (갈림길 좌표 포함)."""
    if full:
        return json.dumps(to_model_format(data), ensure_ascii=False)
    out = {}
    for k, v in data.items():
        if k == "branch_paths":
            continue
        if k == "areas":
            out["branch_count"] = len(data.get("branch_paths") or [])
        out[k] = v
    return json.dumps(out, ensure_ascii=False)


def _raw_notes(data, regen):
    """보정을 끈 경우: 모델 출력을 그대로 쓰고, 참고 사항만 적는다."""
    notes = ["자동 보정 꺼짐: 모델의 원본 출력을 그대로 표시"]
    if regen:
        notes.append(f"규칙 위반으로 {regen}회 재생성")
    for key, kind, label in (("combat_count", "combat", "전투"), ("danger_count", "danger", "위험 구역")):
        want = data.pop(key, None)
        have = sum(1 for a in data["areas"] if a["area_type"] == kind)
        if want is not None and want != have:
            notes.append(f"모델이 적은 {label} 수({want})와 실제 {label} 수({have})가 다름")
    want_b = data.pop("branch_count", None)
    if "branch_paths" in data and want_b is not None and want_b != len(data["branch_paths"] or []):   # 학습 버전만 해당
        notes.append(f"모델이 적은 갈림길 수({want_b})와 실제 갈림길 수({len(data['branch_paths'] or [])})가 다름")
    return notes


def on_generate(a1, a2, a3, temperature, seed_text, use_fix=True, retries=0, branch_opt="모델이 정함",
                branch_mode="다시 합류", gen_mode="코드가 생성", gap=COMBAT_GAP_MAX):
    answers = [a1.strip(), a2.strip(), a3.strip()]
    seed = _new_seed(seed_text)
    full = GEN_MODES.get(gen_mode, "code") == "model"
    state = {"session": uuid.uuid4().hex[:8], "answers": answers, "seed": seed, "gap": gap, "full": full,
             "branch_mode": BRANCH_MODES.get(branch_mode, "rejoin"),
             "messages": [], "data": None, "edits": []}
    request = build_request(answers)
    state["messages"] = [{"role": "system", "content": build_system(gap, full)}, {"role": "user", "content": request}]
    try:
        data, raw_errs, regen = _ask_checked(state["messages"], temperature, seed, 0 if use_fix else retries, gap, full)
    except Exception as e:
        return "", f"❌ 생성 실패: {e}", None, "", None, None

    if full and use_fix:
        data, fixes = _fix_full(data, seed, gap, branch_opt, state["branch_mode"])
    elif full:
        fixes = _raw_notes(data, regen)
        data = finalize(data)
    elif use_fix:
        fixes = fix_code(data, seed, gap, branch_opt, state["branch_mode"])
    else:
        fixes = _raw_notes(data, regen)
    state["messages"].append({"role": "assistant", "content": _history_json(data, full)})
    return _commit(state, data, fixes, "generate", request=request, temperature=temperature, gap=gap,
                   raw_errors=raw_errs, use_fix=bool(use_fix), regenerated=regen, gen_mode="model" if full else "code")


def _set_gap(state, gap):
    state["gap"] = gap
    state["messages"][0]["content"] = build_system(gap, state.get("full", False))


def on_vary(strength, state, gap=COMBAT_GAP_MAX):
    if state is None:
        return "", "먼저 **생성**을 눌러주세요.", None, "", None, None
    _set_gap(state, gap)
    state["seed"] = random.randint(0, 2**31 - 1)
    rng = random.Random(state["seed"])
    n_branch = len(state["data"].get("branch_paths") or [])
    data = vary(state["data"], rng, strength, gap)
    fixes = auto_fix(data, rng, gap)
    fixes += scatter_combats(data, rng, gap)
    fixes += auto_fix(data, rng, gap)
    fixes += add_branches(data, _branch_seed(state["seed"]), n_branch, state.get("branch_mode", "rejoin"))
    state["edits"].append(f"(모양 변주, 강도 {strength})")
    state["messages"] += [
        {"role": "user", "content": "[코드로 모양을 변주했다. 이후 수정은 아래 JSON을 기준으로 한다.]"},
        {"role": "assistant", "content": _history_json(data, state.get("full", False))},
    ]
    return _commit(state, data, fixes, "vary", strength=strength)


def on_edit(msg, temperature, state, use_fix=True, retries=0, branch_opt="모델이 정함",
            branch_mode="다시 합류", gap=COMBAT_GAP_MAX):
    msg = msg.strip()
    if state is None:
        return "", "먼저 질문에 답하고 **생성**을 눌러주세요.", None, "", None, None, msg
    _set_gap(state, gap)
    if not msg:
        return (*render(state)[:5], state, "")
    full = state.get("full", False)
    messages = state["messages"] + [{"role": "user", "content": msg}]
    try:
        data, raw_errs, regen = _ask_checked(messages, temperature, state["seed"], 0 if use_fix else retries, gap, full)
    except Exception as e:
        return (*render(state, f"❌ 수정 실패: {e}")[:5], state, msg)

    state["branch_mode"] = BRANCH_MODES.get(branch_mode, "rejoin")
    if full and use_fix:
        data, fixes = _fix_full(data, state["seed"], gap, branch_opt, state["branch_mode"])
    elif full:
        fixes = _raw_notes(data, regen)
        data = finalize(data)
    elif use_fix:
        fixes = fix_code(data, state["seed"], gap, branch_opt, state["branch_mode"], scatter=False)   # 수정은 위치를 흔들지 않는다
    else:
        fixes = _raw_notes(data, regen)
    state["messages"] = messages + [{"role": "assistant", "content": _history_json(data, full)}]
    state["edits"].append(msg)
    return (*_commit(state, data, fixes, "edit", request=msg, temperature=temperature, raw_errors=raw_errs,
                     use_fix=bool(use_fix), regenerated=regen), "")


DEFAULT_FORMAT = next((k for k, v in FORMAT_CHOICES.items() if str(v) == os.environ.get("PCG_FORMAT_VERSION", "1")), "v1 (기존 이름)")


def on_format(fmt, state):
    """결과 JSON과 다운로드 파일을 고른 형식으로 다시 보여준다. 맵 자체는 바뀌지 않는다."""
    if not state or not state.get("data"):
        return gr.update(), gr.update()
    d = export_format(state["data"], FORMAT_CHOICES.get(fmt, 1))
    path = os.path.join(tempfile.mkdtemp(), "layout.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    return json.dumps(d, ensure_ascii=False, indent=2), path


def on_reset():
    return "", "", "", "", "", "", "", "", None, None, None

# ================================================================ UI
with gr.Blocks(title="PCG 레벨 생성기") as demo:
    gr.Markdown(f"# PCG 레벨 레이아웃 생성기\n모델: `{MODEL}` · 모르는 질문은 비워두면 모델이 알아서 정합니다.")
    state = gr.State(None)

    with gr.Row():
        with gr.Column(scale=1):
            answer_boxes = [gr.Textbox(label=q, placeholder=ex, lines=2) for q, ex, _, _ in QUESTIONS]
            with gr.Row():
                temp = gr.Slider(0.0, 1.2, value=0.8, step=0.1, label="창의성 (temperature)")
                seed_box = gr.Textbox(label="seed (비우면 랜덤)", placeholder="예) 1234")
            with gr.Row():
                fix_box = gr.Checkbox(value=True, label="자동 보정 사용 (끄면 모델의 원본 출력 그대로)")
                retry_box = gr.Slider(0, 3, value=0, step=1, label="보정을 껐을 때, 규칙 위반 시 재생성 횟수")
            with gr.Row():
                branch_box = gr.Dropdown(["모델이 정함", "0", "1", "2", "3"], value="모델이 정함",
                                         label="갈림길 개수 (길이 꺾이는 지점에서 갈라짐)")
                branch_mode_box = gr.Dropdown(list(BRANCH_MODES), value="다시 합류", label="갈림길 형태")
            gen_mode_box = gr.Radio(list(GEN_MODES), value=DEFAULT_GEN_MODE, label="갈림길 좌표를 만드는 주체")
            gen_btn = gr.Button("생성", variant="primary")

            gr.Markdown("---\n### 모양만 다르게")
            with gr.Row():
                strength = gr.Slider(0.2, 2.0, value=1.0, step=0.1, label="변주 강도")
                vary_btn = gr.Button("다른 버전 (규칙 유지, 모양만 변주)")

            gr.Markdown("---\n### 수정")
            edit_box = gr.Textbox(label="수정 요청", placeholder="예) 나무 좀 줄이고 전투 하나 더 추가", lines=2)
            with gr.Row():
                edit_btn = gr.Button("수정 적용")
                reset_btn = gr.Button("처음부터")
            history = gr.Markdown()

        with gr.Column(scale=1):
            plot = gr.Plot(label="배치 미리보기")
            check = gr.Markdown()
            fmt_box = gr.Radio(list(FORMAT_CHOICES), value=DEFAULT_FORMAT,
                               label="결과 JSON 형식 (v2: 테마와 무관한 밀도 이름, 갈림길을 shortcut·detour·dead_end로 구분)")
            json_out = gr.Code(language="json", label="결과 JSON")
            file_out = gr.File(label="layout.json 다운로드")

    outputs = [json_out, check, plot, history, file_out, state]
    fmt_io = dict(fn=on_format, inputs=[fmt_box, state], outputs=[json_out, file_out])   # 결과가 바뀔 때마다 고른 형식으로 다시 표시
    gen_btn.click(on_generate, inputs=answer_boxes + [temp, seed_box, fix_box, retry_box, branch_box, branch_mode_box, gen_mode_box], outputs=outputs).then(**fmt_io)
    vary_btn.click(on_vary, inputs=[strength, state], outputs=outputs).then(**fmt_io)
    edit_btn.click(on_edit, inputs=[edit_box, temp, state, fix_box, retry_box, branch_box, branch_mode_box], outputs=outputs + [edit_box]).then(**fmt_io)
    edit_box.submit(on_edit, inputs=[edit_box, temp, state, fix_box, retry_box, branch_box, branch_mode_box], outputs=outputs + [edit_box]).then(**fmt_io)
    fmt_box.change(**fmt_io)
    reset_btn.click(on_reset, outputs=answer_boxes + [seed_box, json_out, check, history, edit_box, plot, file_out, state])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
