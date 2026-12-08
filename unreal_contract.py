"""
언리얼 클라이언트(PCGZoneController.cpp의 ApplyZoneJsonString)가 받아들이는 Zone JSON 계약.

  check(d)   언리얼 파서와 같은 순서·조건으로 검사한다. (통과 여부, 거부 사유)
  clean(d)   LLM 출력(보정 후)을 언리얼이 읽는 필드만 남긴 깨끗한 Zone JSON으로 만든다. 고칠 수 없으면 ValueError.

언리얼이 읽는 필드 (그 밖의 필드는 무시된다)
  theme                      문자열 (필수)
  base_environment           tree_density / rock_density / grass_density  (0~1로 잘라 씀)
  main_path                  path_type("main"), path_width(100~1500으로 잘라 씀), normalized_points[{x, y}] 2개 이상
  areas[]                    area_type(spawn | combat | danger | goal, 모르는 값은 combat으로 처리),
                             normalized_center{x, y}, normalized_radius(0.01~0.30), detail_density(0~1). 하나 이상
  branch_paths[] (선택)      path_type("shortcut" | "branch", 그 밖의 값은 main으로 읽혀 버린다), path_width,
                             normalized_points 2개 이상이고 모든 좌표가 0~1. 하나라도 어기면 응답 전체가 거부된다

게임 진행에 필요한 것 (TryFinishZoneGeneration, UpdateGoalActivation)
  spawn 구역과 goal 구역이 하나씩 있어야 플레이가 시작된다. combat 구역을 모두 끝내야 goal이 열린다 (0개면 바로 열림).
"""
import math

AREA_TYPES = ("spawn", "combat", "danger", "goal")
BRANCH_TYPES = ("shortcut", "branch")
ENV_KEYS = ("tree_density", "rock_density", "grass_density")
# 다른 형식(v2)으로 들어온 이름을 언리얼이 읽는 이름으로 되돌린다
ENV_ALIASES = {"large_prop_density": "tree_density", "obstacle_density": "rock_density", "ground_cover_density": "grass_density"}
BRANCH_ALIASES = {"dead_end": "branch", "detour": "shortcut"}


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def check(d):
    """언리얼 ApplyZoneJsonString과 같은 조건. (True, "") 또는 (False, 거부 사유)."""
    if not isinstance(d, dict):
        return False, "root is not an object"
    if not isinstance(d.get("theme"), str):
        return False, "theme field is missing"
    if not isinstance(d.get("base_environment"), dict):
        return False, "base_environment field is missing"
    mp = d.get("main_path")
    if not isinstance(mp, dict):
        return False, "main_path field is missing"
    pts = mp.get("normalized_points")
    if not isinstance(pts, list):
        return False, "main_path.normalized_points field is missing"
    ok_pts = [p for p in pts if isinstance(p, dict) and _num(p.get("x")) and _num(p.get("y"))]
    if len(ok_pts) < 2:
        return False, "main_path.normalized_points requires at least 2 points"
    areas = d.get("areas")
    if not isinstance(areas, list):
        return False, "areas field is missing"
    if not [a for a in areas if isinstance(a, dict)]:
        return False, "areas array is empty"
    if "branch_paths" in d:
        bps = d["branch_paths"]
        if not isinstance(bps, list):
            return False, "branch_paths must be an array"
        for i, b in enumerate(bps):
            if not isinstance(b, dict):
                return False, f"invalid branch path object (index {i})"
            if "path_width" in b and not _num(b["path_width"]):
                return False, f"invalid branch path width (index {i})"
            bp = b.get("normalized_points")
            if not isinstance(bp, list) or len(bp) < 2:
                return False, f"branch path requires at least two points (index {i})"
            for p in bp:
                if not (isinstance(p, dict) and _num(p.get("x")) and _num(p.get("y"))
                        and 0.0 <= p["x"] <= 1.0 and 0.0 <= p["y"] <= 1.0):
                    return False, f"invalid branch path coordinates (index {i})"
    return True, ""


def playable(d):
    """파싱은 되지만 게임이 시작되지 않는 경우를 잡는다. (True, "") 또는 (False, 사유)."""
    types = [a.get("area_type") for a in d.get("areas", []) if isinstance(a, dict)]
    if types.count("spawn") != 1:
        return False, f"spawn area count is {types.count('spawn')} (must be 1)"
    if types.count("goal") != 1:
        return False, f"goal area count is {types.count('goal')} (must be 1)"
    return True, ""


def _point(p):
    return {"x": round(_clamp(float(p["x"]), 0.0, 1.0), 4), "y": round(_clamp(float(p["y"]), 0.0, 1.0), 4)}


def clean(d):
    """언리얼이 읽는 필드만 남긴 Zone JSON과, 손댄 내용을 적은 목록을 돌려준다. 고칠 수 없으면 ValueError."""
    notes = []
    if not isinstance(d, dict):
        raise ValueError("zone is not an object")

    env_in = d.get("base_environment") or {}
    env_in = {ENV_ALIASES.get(k, k): v for k, v in env_in.items()}
    env = {}
    for k in ENV_KEYS:
        v = env_in.get(k)
        if not _num(v):
            raise ValueError(f"base_environment.{k} is missing")
        env[k] = round(_clamp(float(v), 0.0, 1.0), 3)

    mp = d.get("main_path") or {}
    pts = [_point(p) for p in (mp.get("normalized_points") or [])
           if isinstance(p, dict) and _num(p.get("x")) and _num(p.get("y"))]
    if len(pts) < 2:
        raise ValueError("main_path needs at least 2 points")
    width = mp.get("path_width")
    if not _num(width):
        raise ValueError("main_path.path_width is missing")
    main = {"path_type": "main", "path_width": round(_clamp(float(width), 100.0, 1500.0)), "normalized_points": pts}

    areas = []
    for a in d.get("areas") or []:
        if not isinstance(a, dict):
            continue
        t = str(a.get("area_type", "")).lower()
        c = a.get("normalized_center") or {}
        if t not in AREA_TYPES or not (_num(c.get("x")) and _num(c.get("y"))) or not _num(a.get("normalized_radius")):
            notes.append(f"읽을 수 없는 구역 제외: {a.get('area_type')}")
            continue
        dens = a.get("detail_density")
        areas.append({"area_type": t, "normalized_center": _point(c),
                      "normalized_radius": round(_clamp(float(a["normalized_radius"]), 0.01, 0.30), 4),
                      "detail_density": round(_clamp(float(dens), 0.0, 1.0), 3) if _num(dens) else 0.5})
    # spawn과 goal은 정확히 하나씩: 없으면 메인 길 양 끝에 만들고, 여러 개면 첫 번째만 남긴다
    for t, at in (("spawn", pts[0]), ("goal", pts[-1])):
        same = [a for a in areas if a["area_type"] == t]
        if not same:
            areas.append({"area_type": t, "normalized_center": dict(at), "normalized_radius": 0.05, "detail_density": 0.3})
            notes.append(f"{t} 구역이 없어 메인 길 끝에 추가")
        elif len(same) > 1:
            for extra in same[1:]:
                areas.remove(extra)
            notes.append(f"{t} 구역이 {len(same)}개라 하나만 남김")
    order = {"spawn": 0, "combat": 1, "danger": 1, "goal": 2}
    areas.sort(key=lambda a: order[a["area_type"]])           # spawn 먼저, goal 마지막 (전투·위험 구역의 순서는 그대로)

    out = {"theme": str(d.get("theme") or "forest"), "base_environment": env, "main_path": main, "areas": areas}

    branches = []
    for i, b in enumerate(d.get("branch_paths") or []):
        if not isinstance(b, dict):
            continue
        raw = b.get("normalized_points") or []
        bp = [_point(p) for p in raw if isinstance(p, dict) and _num(p.get("x")) and _num(p.get("y"))]
        if len(bp) < 2 or len(bp) != len(raw):
            notes.append(f"갈림길 {i + 1} 제외: 점이 2개 미만이거나 좌표가 잘못됨")
            continue
        t = str(b.get("path_type", "branch")).lower()
        t = BRANCH_ALIASES.get(t, t)
        if t not in BRANCH_TYPES:
            t = "branch"
        w = b.get("path_width")
        branches.append({"path_type": t, "path_width": round(_clamp(float(w), 100.0, 1500.0)) if _num(w) else main["path_width"],
                         "normalized_points": bp})
    if branches:
        out["branch_paths"] = branches

    ok, why = check(out)
    if ok:
        ok, why = playable(out)
    if not ok:
        raise ValueError(why)
    return out, notes
