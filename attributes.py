"""
맵의 "의도 속성"을 다루는 모듈.

  sample_attrs()   : 사용자가 요청할 법한 속성 조합을 무작위로 뽑는다 (테마, 밀도, 길 모양·너비, 전투 수·크기·배치)
  build_layout()   : 속성에 정확히 맞는 유효한 레이아웃 JSON을 코드로 만든다 (역방향 생성의 정답)
  check_intent()   : 어떤 레이아웃이 속성을 반영했는지 항목별로 판정한다 (교사 출력 필터링과 평가에 사용)
  make_edit()      : 레이아웃에 대한 수정 요청과 수정 결과 쌍을 만든다

속성 중 사용자가 "언급한" 것만 mention 목록에 들어가고, 판정도 언급된 속성에 대해서만 한다.
"""
import copy
import math
import random

import pcg_core as core

THEMES = ["forest", "grassland", "desert", "snow"]
THEME_KO = {"forest": "숲", "grassland": "초원(들판)", "desert": "사막", "snow": "설원(눈 덮인 곳)"}
# 테마별 기본 (나무, 바위, 풀) 수준. 사용자가 따로 말하지 않으면 이 수준을 따른다.
THEME_DEFAULT = {
    "forest": ("high", "low", "mid"),
    "grassland": ("low", "low", "high"),
    "desert": ("low", "high", "low"),
    "snow": ("mid", "mid", "low"),
}

# 생성할 때 쓰는 범위(좁게)와 판정할 때 쓰는 범위(넓게)를 따로 둔다.
DENS_BUILD = {"low": (0.05, 0.2), "mid": (0.4, 0.6), "high": (0.75, 0.9)}
DENS_CHECK = {"low": (0.0, 0.3), "mid": (0.3, 0.7), "high": (0.65, 1.0)}
WIDTH_BUILD = {"narrow": (250, 400), "normal": (450, 700), "wide": (900, 1300)}
WIDTH_CHECK = {"narrow": (200, 420), "normal": (400, 880), "wide": (850, 1500)}
RADIUS_BUILD = {"small": [0.03, 0.04, 0.05], "medium": [0.07, 0.08], "large": [0.11, 0.12, 0.13]}
RADIUS_CHECK = {"small": (0.03, 0.065), "medium": (0.055, 0.1), "large": (0.095, 0.15)}
DETAIL_BUILD = {"small": (0.3, 0.4), "medium": (0.5, 0.6), "large": (0.7, 0.9)}

# ---------------------------------------------------------------- 속성 샘플링
def sample_attrs(rng, focus=None, boost=1.5):
    """focus에 든 속성(예: {\"shape\", \"size\", \"pacing\"})은 언급될 확률을 boost배로 올린다 (최대 0.95).
    교사가 자주 틀려 증류 데이터에서 빠지기 쉬운 속성을 입력에 더 많이 넣기 위한 것이다.
    focus가 없으면 예전과 똑같이 뽑는다 (난수를 쓰는 순서도 같아서 같은 seed면 같은 결과)."""
    p = lambda base, k: min(0.95, base * boost) if focus and k in focus else base
    theme = rng.choice(THEMES)
    a = {"theme": theme, "mention": []}
    if rng.random() < p(0.9, "theme"):
        a["mention"].append("theme")

    base = dict(zip(("tree", "rock", "grass"), THEME_DEFAULT[theme]))
    for k in ("tree", "rock", "grass"):
        lvl = base[k]
        if rng.random() < p(0.35, k):                 # 사용자가 직접 언급하는 경우
            if rng.random() < 0.4:                    # 그중 일부는 테마 기본값과 다른 요청 (예: 나무 많은 사막)
                lvl = rng.choice(["low", "mid", "high"])
            a["mention"].append(k)
        a[k] = lvl

    a["shape"] = rng.choices(["straight", "gentle", "winding"], [0.25, 0.3, 0.45])[0]
    if rng.random() < p(0.85, "shape"):
        a["mention"].append("shape")
    a["width"] = rng.choices(["narrow", "normal", "wide"], [0.25, 0.5, 0.25])[0]
    if a["width"] != "normal":
        a["mention"].append("width")

    if rng.random() < p(0.85, "count"):
        a["count"] = rng.choices([0, 1, 2, 3, 4], [0.12, 0.3, 0.3, 0.2, 0.08])[0]
        a["mention"].append("count")
    else:
        a["count"] = 1                                # 언급이 없으면 1 (시스템 프롬프트 규칙)

    a["size"], a["pacing"] = "medium", "even"
    if a["count"] >= 1 and rng.random() < p(0.5, "size"):
        a["size"] = rng.choice(["small", "large"] + (["increasing"] if a["count"] >= 2 else []))
        a["mention"].append("size")
    if a["count"] >= 1 and rng.random() < p(0.4, "pacing"):
        a["pacing"] = rng.choice(["front", "back"] + (["even"] if a["count"] >= 2 else []))
        a["mention"].append("pacing")

    a["danger"] = 1                                   # 위험 구역: 말하지 않으면 1
    if rng.random() < p(0.3, "danger"):
        a["danger"] = rng.choices([0, 1, 2, 3], [0.4, 0.2, 0.3, 0.1])[0]
        a["mention"].append("danger")

    a["branch"] = 0                                   # 갈림길: 말하지 않으면 0
    if rng.random() < p(0.4, "branch"):
        a["branch"] = rng.choice([1, 1, 1, 2, 2, 3])
        a["mention"].append("branch")

    if len(a["mention"]) < 2:                         # 너무 빈 요청은 피한다
        for k in ("theme", "shape"):
            if k not in a["mention"]:
                a["mention"].append(k)
    return a


def describe_attrs(a):
    """작가 LLM에게 줄 '언급할 내용' 목록 (한국어). 언급된 속성만 포함."""
    m, out = a["mention"], {"env": [], "path": [], "flow": []}
    if "theme" in m:
        out["env"].append(f"테마: {THEME_KO[a['theme']]}")
    words = {
        "tree": {"low": "나무가 거의 없거나 듬성듬성함", "mid": "나무가 적당히 있음", "high": "나무가 빽빽하고 울창함"},
        "rock": {"low": "바위가 거의 없음", "mid": "바위가 군데군데 있음", "high": "바위가 많고 울퉁불퉁 솟아 있음"},
        "grass": {"low": "풀이 거의 없는 맨땅", "mid": "풀이 적당히 있음", "high": "풀이 무성함"},
    }
    for k in ("tree", "rock", "grass"):
        if k in m:
            out["env"].append(words[k][a[k]])
    if "shape" in m:
        out["path"].append({"straight": "길이 곧게 뻗어 있음", "gentle": "길이 완만하게 휘어짐",
                            "winding": "길이 구불구불하게(꼬불꼬불, 이리저리) 꺾임"}[a["shape"]])
    if "width" in m:
        out["path"].append({"narrow": "좁은 길(오솔길)", "wide": "넓은 길(큰길)"}[a["width"]])
    if "branch" in m:
        out["path"].append("갈림길(샛길)이 하나 있음" if a["branch"] == 1 else f"갈림길(샛길)이 {a['branch']}개 있음")
    if "count" in m:
        out["flow"].append("전투 없이 조용히 지나감" if a["count"] == 0 else f"전투가 {a['count']}번 있음")
    if "danger" in m:
        out["flow"].append("위험 구역 없이 안전함" if a["danger"] == 0 else f"위험 구역(함정 지대)이 {a['danger']}곳 있음")
    if "size" in m:
        out["flow"].append({"small": "전투 규모가 작고 가벼움", "large": "전투 규모가 크고 격렬함",
                            "increasing": "뒤로 갈수록 전투가 커져서 마지막 전투가 가장 큼"}[a["size"]])
    if "pacing" in m:
        out["flow"].append({"front": "전투가 초반에 몰려 있음", "back": "전투가 후반(도착 직전)에 몰려 있음",
                            "even": "전투가 처음부터 끝까지 고르게 나뉘어 있음"}[a["pacing"]])
    return out

# ---------------------------------------------------------------- 길 모양 지표
def tortuosity(pts):
    """굴곡도 = 실제 길 길이 / 시작-끝 직선거리 (곧은 길은 1에 가깝다)"""
    length = sum(math.hypot(pts[i + 1]["x"] - pts[i]["x"], pts[i + 1]["y"] - pts[i]["y"]) for i in range(len(pts) - 1))
    straight = math.hypot(pts[-1]["x"] - pts[0]["x"], pts[-1]["y"] - pts[0]["y"]) or 1e-9
    return length / straight


def direction_changes(pts, min_turn_deg=12):
    """길이 꺾이는 방향(좌/우)이 바뀐 횟수. 작은 흔들림은 무시."""
    signs = []
    for i in range(1, len(pts) - 1):
        ax, ay = pts[i]["x"] - pts[i - 1]["x"], pts[i]["y"] - pts[i - 1]["y"]
        bx, by = pts[i + 1]["x"] - pts[i]["x"], pts[i + 1]["y"] - pts[i]["y"]
        cross, dot = ax * by - ay * bx, ax * bx + ay * by
        if abs(math.degrees(math.atan2(cross, dot))) >= min_turn_deg:
            signs.append(1 if cross > 0 else -1)
    return sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])


SHAPE_STRICT = {  # 생성할 때: 범주가 확실히 구분되게
    "straight": lambda t, c: t < 1.03,
    "gentle": lambda t, c: 1.05 <= t < 1.3 and c <= 2,
    "winding": lambda t, c: t >= 1.5 and c >= 3,
}
SHAPE_LOOSE = {   # 판정할 때: 경계는 너그럽게
    "straight": lambda t, c: t < 1.08,
    "gentle": lambda t, c: 1.03 <= t < 1.6,
    "winding": lambda t, c: t >= 1.3 and c >= 2,
}

# ---------------------------------------------------------------- 레이아웃 생성 (역방향)
def _make_path(shape, rng):
    for _ in range(200):
        sx, sy = rng.uniform(0.08, 0.92), rng.uniform(0.08, 0.92)
        ang, L = rng.uniform(0, 2 * math.pi), rng.uniform(0.6, 0.95)
        ex, ey = sx + L * math.cos(ang), sy + L * math.sin(ang)
        if not (0.06 <= ex <= 0.94 and 0.06 <= ey <= 0.94):
            continue
        ux, uy = math.cos(ang), math.sin(ang)
        nx, ny = -uy, ux
        if shape == "straight":
            n = rng.choice([1, 1, 2])
            offs = [rng.uniform(-0.012, 0.012) for _ in range(n)]
        elif shape == "gentle":
            n = 3
            if rng.random() < 0.5:                    # 한쪽으로 휘는 호
                a = rng.uniform(0.18, 0.32) * rng.choice([-1, 1])
                offs = [a * L * math.sin(math.pi * (i + 1) / (n + 1)) for i in range(n)]
            else:                                     # S자
                a = rng.uniform(0.10, 0.18) * rng.choice([-1, 1])
                offs = [a * L * math.sin(2 * math.pi * (i + 1) / (n + 1)) for i in range(n)]
        else:
            n = rng.randint(4, 7)
            a, s = rng.uniform(0.12, 0.2), rng.choice([-1, 1])
            offs = [s * a * L * (-1) ** i * rng.uniform(0.85, 1.1) for i in range(n)]
        pts = [{"x": sx, "y": sy}]
        for i, off in enumerate(offs):
            t = (i + 1) / (n + 1) + rng.uniform(-0.1, 0.1) / (n + 1)
            pts.append({"x": sx + ux * L * t + nx * off, "y": sy + uy * L * t + ny * off})
        pts.append({"x": ex, "y": ey})
        if any(not (0.04 <= p["x"] <= 0.96 and 0.04 <= p["y"] <= 0.96) for p in pts):
            continue
        pts = [{"x": round(p["x"], 2), "y": round(p["y"], 2)} for p in pts]
        if core.path_overlaps(pts):
            continue
        if SHAPE_STRICT[shape](tortuosity(pts), direction_changes(pts)):
            return pts
    return None


def _combat_plan(a, rng):
    n = a["count"]
    if n == 0:
        return []
    if a["pacing"] == "front":
        ts = sorted(rng.uniform(0.15, 0.42) for _ in range(n))
    elif a["pacing"] == "back":
        ts = sorted(rng.uniform(0.58, 0.88) for _ in range(n))
    else:
        ts = [0.2 + 0.65 * (i + 0.5) / n + rng.uniform(-0.03, 0.03) for i in range(n)]
    if a["size"] == "increasing":
        sizes = {2: ["small", "large"], 3: ["small", "medium", "large"], 4: ["small", "medium", "medium", "large"]}[n]
    else:
        sizes = [a["size"]] * n
    return list(zip(ts, sizes))


def fmt_layout(d, combat_count=None):
    """필드 순서와 소수 자릿수를 통일한 최종 JSON (학습 정답 형식). combat_count, danger_count, branch_count는 areas 앞에 둔다.
    갈림길 좌표(branch_paths)는 넣지 않는다 (기본 버전에서는 코드가 만들고, 학습 버전 정답은 build_full이 따로 만든다)."""
    pts = [{"x": round(p["x"], 2), "y": round(p["y"], 2)} for p in d["main_path"]["normalized_points"]]
    areas = []
    for ar in d["areas"]:
        c = ar["normalized_center"]
        areas.append({"area_type": ar["area_type"],
                      "normalized_center": {"x": round(c["x"], 2), "y": round(c["y"], 2)},
                      "normalized_radius": round(ar["normalized_radius"], 2),
                      "detail_density": round(ar["detail_density"], 1)})
    for ar in areas:                                   # spawn/goal은 반올림한 길 끝점과 정확히 일치시킨다
        if ar["area_type"] == "spawn":
            ar["normalized_center"] = dict(pts[0])
        elif ar["area_type"] == "goal":
            ar["normalized_center"] = dict(pts[-1])
    n = sum(1 for ar in areas if ar["area_type"] == "combat") if combat_count is None else combat_count
    return {
        "theme": d["theme"],
        "base_environment": {k: round(d["base_environment"][k], 2) for k in ("tree_density", "rock_density", "grass_density")},
        "main_path": {"path_type": "main", "path_width": int(round(d["main_path"]["path_width"] / 10) * 10), "normalized_points": pts},
        "combat_count": n,
        "danger_count": sum(1 for ar in areas if ar["area_type"] == "danger"),
        "branch_count": int(d.get("branch_count", 0)),
        "areas": areas,
    }


def strip_count(d):
    return {k: v for k, v in d.items() if k != "combat_count"}


def build_layout(a, rng, tries=40):
    """속성 a에 맞는 유효한 레이아웃을 만든다. 실패하면 None."""
    for _ in range(tries):
        pts = _make_path(a["shape"], rng)
        if pts is None:
            return None
        env = {f"{k}_density": rng.uniform(*DENS_BUILD[a[k]]) for k in ("tree", "rock", "grass")}
        areas = [{"area_type": "spawn", "normalized_center": dict(pts[0]),
                  "normalized_radius": rng.choice([0.04, 0.05]), "detail_density": 0.2}]
        for t, size in _combat_plan(a, rng):
            areas.append({"area_type": "combat", "normalized_center": core.point_at_progress(pts, t),
                          "normalized_radius": rng.choice(RADIUS_BUILD[size]),
                          "detail_density": rng.uniform(*DETAIL_BUILD[size])})
        areas.append({"area_type": "goal", "normalized_center": dict(pts[-1]),
                      "normalized_radius": rng.choice([0.05, 0.06]), "detail_density": rng.choice([0.3, 0.4, 0.5])})
        d = {"theme": a["theme"], "base_environment": env,
             "main_path": {"path_type": "main", "path_width": rng.uniform(*WIDTH_BUILD[a["width"]]), "normalized_points": pts},
             "combat_count": a["count"], "danger_count": a["danger"], "branch_count": a["branch"], "areas": areas}
        core.auto_fix(d, rng)                          # 겹침 등 정리 (combat_count는 여기서 소비됨)
        out = fmt_layout(d)
        if core.validate(strip_count(out)):
            continue
        if all(check_intent(a, out, strict_all=True).values()):
            return out
    return None

# ---------------------------------------------------------------- 의도 반영 판정
def _in(v, rng_):
    return rng_[0] <= v <= rng_[1]


def check_intent(a, d, strict_all=False):
    """언급된 속성별 반영 여부. strict_all=True면 언급 여부와 상관없이 모든 속성을 검사 (정답 생성용)."""
    m = set(a["mention"]) if not strict_all else {"theme", "tree", "rock", "grass", "shape", "width", "count", "size", "pacing", "branch", "danger"}
    pts = d["main_path"]["normalized_points"]
    combats = [x for x in d["areas"] if x["area_type"] == "combat"]
    res = {}
    if "theme" in m:
        res["theme"] = d["theme"] == a["theme"]
    for k in ("tree", "rock", "grass"):
        if k in m:
            res[k] = _in(d["base_environment"][f"{k}_density"], DENS_CHECK[a[k]])
    if "shape" in m and len(pts) >= 2:
        res["shape"] = SHAPE_LOOSE[a["shape"]](tortuosity(pts), direction_changes(pts))
    if "width" in m:
        res["width"] = _in(d["main_path"]["path_width"], WIDTH_CHECK[a["width"]])
    res["count"] = len(combats) == a["count"]          # 언급이 없어도 기본값(1)을 지켜야 한다
    res["danger"] = sum(1 for x in d["areas"] if x["area_type"] == "danger") == a.get("danger", 1)   # 언급이 없으면 1
    # 갈림길 수: 언급이 없으면 0이어야 한다. 학습 버전 출력이면 실제로 적은 갈림길 개수까지 맞아야 한다.
    res["branch"] = int(d.get("branch_count", 0)) == a.get("branch", 0) and \
        ("branch_paths" not in d or len(d["branch_paths"]) == a.get("branch", 0))
    if combats and len(combats) == a["count"]:
        prog = sorted((core.progress_of(c["normalized_center"], pts), c["normalized_radius"]) for c in combats)
        radii = [r for _, r in prog]
        if "size" in m:
            if a["size"] == "increasing":
                res["size"] = len(radii) >= 2 and radii[-1] == max(radii) and radii[-1] >= radii[0] + 0.02
            else:
                res["size"] = all(_in(r, RADIUS_CHECK[a["size"]]) for r in radii)
        if "pacing" in m:
            mean = sum(t for t, _ in prog) / len(prog)
            if a["pacing"] == "front":
                res["pacing"] = mean < 0.45
            elif a["pacing"] == "back":
                res["pacing"] = mean > 0.55
            else:
                res["pacing"] = len(prog) < 2 or (prog[-1][0] - prog[0][0] >= 0.3 and 0.3 <= mean <= 0.7)
    else:
        for k in ("size", "pacing"):
            if k in m and a["count"] >= 1:
                res[k] = False
    return res

# ---------------------------------------------------------------- 수정 요청 데이터
_EDITS = {
    "tree_up": ["나무를 더 많이 심어줘", "나무 좀 더 빽빽하게 해줘", "숲이 더 우거졌으면 좋겠어"],
    "tree_down": ["나무 좀 줄여줘", "나무가 너무 많아, 듬성듬성하게 해줘", "나무를 확 줄여줘"],
    "rock_up": ["바위를 더 많이 깔아줘", "바위가 더 울퉁불퉁 솟아 있으면 좋겠어", "돌을 더 늘려줘"],
    "rock_down": ["바위 좀 치워줘", "바위를 줄여줘", "돌이 너무 많아, 줄여줘"],
    "grass_up": ["풀을 더 무성하게 해줘", "풀 좀 더 깔아줘", "풀이 더 많았으면 해"],
    "grass_down": ["풀을 줄여줘", "풀 거의 없게 해줘", "바닥에 풀이 너무 많아"],
    "wider": ["길을 더 넓게 해줘", "길 좀 넓혀줘", "큰길로 바꿔줘"],
    "narrower": ["길을 좁게 해줘", "오솔길처럼 좁혀줘", "길 폭 좀 줄여줘"],
    "add_combat": ["전투 하나 더 추가해줘", "싸움을 한 번 더 넣어줘", "전투 구역 하나 늘려줘"],
    "remove_combat": ["전투 하나 빼줘", "싸움을 한 번 줄여줘", "전투 구역 하나 없애줘"],
    "theme": ["{t} 테마로 바꿔줘", "배경을 {t}(으)로 바꿔줘", "{t} 느낌으로 바꿔줘"],
    "add_danger": ["위험 구역 하나 더 넣어줘", "함정 지대를 하나 추가해줘", "위험한 곳을 한 군데 더 만들어줘"],
    "remove_danger": ["위험 구역은 없애줘", "함정 지대 다 빼줘", "위험한 곳 없이 안전하게 해줘"],
    "add_branch": ["갈림길 하나 추가해줘", "샛길을 하나 더 내줘", "옆으로 빠지는 길 하나 만들어줘"],
    "remove_branch": ["갈림길은 없애줘", "샛길 다 빼줘", "갈래길 없이 한 길로만 해줘"],
}


def make_edit(layout, rng):
    """(수정 요청 문장, 수정된 레이아웃). 요청한 부분만 바꾸고 나머지는 유지한다. 만들 수 없으면 None."""
    d = copy.deepcopy(strip_count(layout))
    env, combats = d["base_environment"], [x for x in d["areas"] if x["area_type"] == "combat"]
    kinds = ["wider" if d["main_path"]["path_width"] < 850 else "narrower", "add_combat", "theme"]
    for k in ("tree", "rock", "grass"):
        v = env[f"{k}_density"]
        if v <= 0.65:
            kinds.append(f"{k}_up")
        if v >= 0.35:
            kinds.append(f"{k}_down")
    if combats:
        kinds.append("remove_combat")
    dangers = [x for x in d["areas"] if x["area_type"] == "danger"]
    kinds.append("add_danger" if len(dangers) < core.DANGER_MAX else "remove_danger")
    if dangers:
        kinds.append("remove_danger")
    kinds.append("add_branch" if d.get("branch_count", 0) < core.BRANCH_MAX else "remove_branch")
    if d.get("branch_count", 0) > 0:
        kinds.append("remove_branch")
    kind = rng.choice(kinds)
    text = rng.choice(_EDITS[kind])

    if kind.endswith("_up") or kind.endswith("_down"):
        key = kind.split("_")[0] + "_density"
        env[key] = round(min(0.9, env[key] + 0.3) if kind.endswith("_up") else max(0.1, env[key] - 0.3), 2)
    elif kind == "wider":
        d["main_path"]["path_width"] = rng.choice([900, 1000, 1100])
    elif kind == "narrower":
        d["main_path"]["path_width"] = rng.choice([300, 350, 400])
    elif kind == "theme":
        new = rng.choice([t for t in THEMES if t != d["theme"]])
        d["theme"] = new
        text = text.format(t=THEME_KO[new].split("(")[0])
    elif kind == "add_danger":
        d["danger_count"] = len(dangers) + 1
        core.auto_fix(d, rng)
        if sum(1 for x in d["areas"] if x["area_type"] == "danger") != len(dangers) + 1:
            return None
    elif kind == "remove_danger":
        d["areas"] = [x for x in d["areas"] if x["area_type"] != "danger"]
    elif kind == "add_branch":
        d["branch_count"] = d.get("branch_count", 0) + 1
    elif kind == "remove_branch":
        d["branch_count"] = 0
    elif kind == "remove_combat":
        d["areas"].remove(rng.choice(combats))
    elif kind == "add_combat":
        pts = d["main_path"]["normalized_points"]
        used = sorted([0.05] + [core.progress_of(c["normalized_center"], pts) for c in combats] + [0.95])
        i = max(range(len(used) - 1), key=lambda j: used[j + 1] - used[j])
        t = (used[i] + used[i + 1]) / 2
        d["areas"].insert(len(d["areas"]) - 1, {"area_type": "combat", "normalized_center": core.point_at_progress(pts, t),
                                                "normalized_radius": 0.07, "detail_density": 0.5})
        d["combat_count"] = len(combats) + 1
        core.auto_fix(d, rng)
        if sum(1 for x in d["areas"] if x["area_type"] == "combat") != len(combats) + 1:
            return None
    out = fmt_layout(d)
    if core.validate(strip_count(out)):
        return None
    return text, out

# ---------------------------------------------------------------- 학습 버전 (모델이 갈림길 좌표까지 출력) 정답 만들기
def to_base(d):
    """완성본(최종 JSON 또는 학습 버전 형식) → 기본 형식. 갈림길 좌표를 빼고 개수 필드만 남긴다."""
    nb = len(d["branch_paths"]) if "branch_paths" in d else int(d.get("branch_count", 0))
    return fmt_layout({"theme": d["theme"], "base_environment": d["base_environment"], "main_path": d["main_path"],
                       "branch_count": nb, "areas": d["areas"]})


def branches_fit(layout, seed=0):
    """기본 버전 레이아웃을 앱의 후처리(fix_code, 평가와 같은 설정)에 넣었을 때 요청한 갈림길이 다 놓이는지.
    기본 버전 학습 정답은 갈림길 '개수'만 담으므로, 추론 때 코드가 그 개수를 실제로 놓을 수 있는 레이아웃만 정답으로 쓴다."""
    want = int(layout.get("branch_count", 0) or 0)
    if want <= 0:
        return True
    d = copy.deepcopy(layout)
    try:
        core.fix_code(d, seed, core.COMBAT_GAP_MAX, scatter=False)
    except Exception:
        return False
    return len(d.get("branch_paths") or []) >= min(want, core.BRANCH_MAX)


def build_full(base, seed, scatter=True, mode="rejoin", first=0, tries=6):
    """기본 형식 레이아웃에 코드로 갈림길을 붙여 학습 버전의 정답을 만든다.
    추론 때 코드가 하던 일(구역 좌우 배치, 갈림길 생성)을 정답에 미리 담아, 학생이 통째로 배우게 한다.
    요청한 갈림길 개수를 다 만들고 모든 규칙을 지킨 경우만 (정답, 사용한 시도 번호)를 돌려준다. 실패하면 (None, None)."""
    want = int(base.get("branch_count", 0))
    for k in [first] + [x for x in range(tries) if x != first]:
        d = {"theme": base["theme"], "base_environment": dict(base["base_environment"]),
             "main_path": copy.deepcopy(base["main_path"]),
             "areas": copy.deepcopy(base["areas"])}
        rng = random.Random(seed * 31 + k)
        if scatter:
            core.scatter_combats(d, rng)
            core.auto_fix(d, rng)
        d = fmt_layout(d)                                  # 자릿수를 먼저 통일하고, 그 좌표 위에 갈림길을 만든다
        d.pop("combat_count"), d.pop("danger_count"), d.pop("branch_count")
        if core.validate(d):
            continue
        core.add_branches(d, core._branch_seed(seed * 31 + k), want, mode)
        if len(d.get("branch_paths") or []) != want:
            continue
        core.round_final(d)
        if core.validate(d):
            continue
        return core.to_model_format(d), k
    return None, None


def make_edit_full(full_a, rng, seed, first=0):
    """학습 버전용 수정 예시. 완성본 A에서 요청한 부분만 바꾼 완성본 B를 만든다 (위치는 다시 흔들지 않는다)."""
    r = make_edit(to_base(full_a), rng)
    if not r:
        return None
    full_b, _ = build_full(r[1], seed, scatter=False, first=first)
    return (r[0], full_b) if full_b else None
