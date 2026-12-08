"""
Zone JSON 형식 변환기 (v1 ↔ v2). 다른 패키지 없이 파이썬만 있으면 된다.

  v1: 기존 형식. tree_density / rock_density / grass_density, 갈림길 path_type은 shortcut / branch
  v2: 일반화된 이름. large_prop_density / obstacle_density / ground_cover_density,
      갈림길 path_type은 shortcut(메인 길보다 짧음) / detour(같거나 김) / dead_end(막다른 길), 합류형에는 length_ratio 추가

값은 그대로이고 이름만 바뀐다. 입력 파일의 버전은 format_version 키로 알아서 구분한다.

사용:
    python convert_format.py layout.json --to 2              # 화면에 출력
    python convert_format.py layout.json --to 2 -o out.json   # 파일로 저장
"""
import argparse
import json
import math

# v1 이름 → v2 이름 (app.py의 V2_ENV_KEYS와 같아야 한다)
V2_ENV_KEYS = {
    "tree_density": "large_prop_density",      # 테마의 큰 오브젝트 (숲: 나무, 사막: 선인장·고목, 설원: 침엽수)
    "rock_density": "obstacle_density",        # 장애물 (바위, 얼음덩이, 잔해)
    "grass_density": "ground_cover_density",   # 바닥을 덮는 것 (풀, 마른 덤불, 눈더미)
}


def _dist(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def _joint_index(pts, q):
    """q가 메인 길의 안쪽 점(시작·끝 제외)과 일치하면 그 번호, 아니면 None."""
    j = min(range(len(pts)), key=lambda i: _dist(pts[i], q))
    return j if _dist(pts[j], q) <= 0.01 and 0 < j < len(pts) - 1 else None


def branch_length_ratio(d, b):
    """다시 합류하는 갈림길의 길이 ÷ 같은 구간의 메인 길 길이. 막다른 길이면 None."""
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
    back = {v: k for k, v in V2_ENV_KEYS.items()}
    out = {"theme": d["theme"], "base_environment": {back.get(k, k): v for k, v in d["base_environment"].items()},
           "main_path": d["main_path"], "areas": d["areas"]}
    branches = [{"path_type": "branch" if b["path_type"] == "dead_end" else "shortcut",
                 "path_width": b["path_width"], "normalized_points": b["normalized_points"]}
                for b in d.get("branch_paths") or []]
    if branches:
        out["branch_paths"] = branches
    return out


def main():
    ap = argparse.ArgumentParser(description="Zone JSON 형식 변환 (v1 ↔ v2)")
    ap.add_argument("file")
    ap.add_argument("--to", type=int, choices=[1, 2], required=True, help="바꿀 형식 버전")
    ap.add_argument("-o", "--out", help="저장할 파일 (없으면 화면에 출력)")
    args = ap.parse_args()
    with open(args.file, encoding="utf-8") as f:
        d = json.load(f)
    src = 2 if d.get("format_version") == 2 else 1
    if src != args.to:
        d = to_v2(d) if args.to == 2 else to_v1(d)
    text = json.dumps(d, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"v{src} → v{args.to} 저장: {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
