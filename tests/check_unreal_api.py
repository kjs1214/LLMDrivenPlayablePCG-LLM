"""
언리얼 연동 점검. 두 가지를 본다.
  1) unreal_contract가 언리얼 소스에 들어 있는 샘플 Zone JSON을 통과시키고, 깨진 입력은 걸러내는지 (서버 불필요)
  2) API에 언리얼과 같은 본문을 보냈을 때, 응답이 언리얼 파서 조건과 게임 시작 조건을 모두 만족하는지

사용:
    python tests/check_unreal_api.py                                  # 1)만
    python tests/check_unreal_api.py http://127.0.0.1:8100 30          # 1) + API에 30번 요청
"""
import copy
import json
import os
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import unreal_contract as UC

SAMPLE = json.load(open(os.path.join(ROOT, "examples", "unreal_sample_zone.json"), encoding="utf-8"))
REQUEST = json.load(open(os.path.join(ROOT, "examples", "unreal_request.json"), encoding="utf-8"))
PLAYER_LINES = [
    "숲이고 나무가 빽빽해. 길은 곧고 넓어. 전투는 한 번",
    "사막 같은 곳, 바위투성이에 구불구불한 좁은 길. 갈림길 세 개, 전투 세 번",
    "눈 덮인 들판. 전투는 없고 위험한 구역만 두 군데",
    "풀이 무성한 초원에 완만한 길. 큰 전투 하나, 샛길 하나",
    "아무거나 재밌게 만들어줘",
]


def unit_checks():
    ok, why = UC.check(SAMPLE)
    assert ok, f"언리얼 샘플이 거부됨: {why}"
    zone, notes = UC.clean(SAMPLE)
    assert UC.check(zone)[0] and UC.playable(zone)[0]
    assert set(zone) <= {"theme", "base_environment", "main_path", "areas", "branch_paths"}

    bad = copy.deepcopy(SAMPLE); bad["branch_paths"][0]["normalized_points"][0]["x"] = 1.2
    assert not UC.check(bad)[0], "범위 밖 갈림길 좌표는 언리얼이 거부해야 함"
    assert UC.check(UC.clean(bad)[0])[0], "clean이 범위 밖 좌표를 고쳐야 함"

    bad = copy.deepcopy(SAMPLE); bad["branch_paths"][0]["normalized_points"] = bad["branch_paths"][0]["normalized_points"][:1]
    assert not UC.check(bad)[0]
    assert "branch_paths" not in UC.clean(bad)[0], "점이 하나뿐인 갈림길은 빼야 함"

    v2 = copy.deepcopy(SAMPLE)
    v2["base_environment"] = {"large_prop_density": 0.1, "obstacle_density": 0.6, "ground_cover_density": 0.5}
    v2["branch_paths"][0]["path_type"] = "dead_end"
    z = UC.clean(v2)[0]
    assert z["base_environment"]["rock_density"] == 0.6 and z["branch_paths"][0]["path_type"] == "branch"

    no_goal = copy.deepcopy(SAMPLE); no_goal["areas"] = [a for a in no_goal["areas"] if a["area_type"] != "goal"]
    assert not UC.playable(no_goal)[0]
    assert UC.playable(UC.clean(no_goal)[0])[0], "goal이 없으면 메인 길 끝에 만들어야 함"

    extra = dict(copy.deepcopy(SAMPLE), combat_count=2, danger_count=1, branch_count=1, format_version=1)
    assert "combat_count" not in UC.clean(extra)[0]
    for broken in ({}, {"theme": "forest"}, dict(SAMPLE, main_path={"path_width": 500, "normalized_points": [{"x": 0.1, "y": 0.1}]})):
        try:
            UC.clean(broken); raise AssertionError("고칠 수 없는 입력인데 통과함")
        except ValueError:
            pass
    print("계약 검사 단위 점검 통과 (언리얼 샘플 통과, 깨진 입력 7종 처리)")


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, json.loads(r.read().decode("utf-8")), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}"), dict(e.headers)


def api_checks(base, n):
    fails, branches, fallback = 0, 0, 0
    for path in ("/generate-zone", "/llm/generate-zone"):
        for i in range(n if path == "/generate-zone" else 2):
            body = copy.deepcopy(REQUEST)
            body["dialogue"][1]["text"] = PLAYER_LINES[i % len(PLAYER_LINES)]
            if i % 3 == 0:                                   # 질문 하나짜리 대화도 섞는다
                body["dialogue"] = body["dialogue"][:2]
            code, zone, headers = post(base + path, body)
            ok, why = (False, f"HTTP {code}: {zone}") if code != 200 else UC.check(zone)
            if ok:
                ok, why = UC.playable(zone)
            if ok and set(zone) - {"theme", "base_environment", "main_path", "areas", "branch_paths"}:
                ok, why = False, f"언리얼이 안 읽는 필드가 남음: {sorted(zone)}"
            if not ok:
                fails += 1
                print(f"  실패 {path} #{i}: {why}")
            else:
                branches += len(zone.get("branch_paths", []))
                fallback += headers.get("x-fallback", headers.get("X-Fallback", "0")) == "1"
    code, detail, _ = post(base + "/generate-zone", {"dialogue": [{"speaker": "npc", "text": "질문만 있음"}]})
    assert code == 400, f"플레이어 답변이 없는 요청은 400이어야 함 (받은 코드 {code})"
    print(f"API 점검: {n + 2}건 중 실패 {fails}건 · 갈림길 합계 {branches}개 · 기본 맵 사용 {fallback}건 · 빈 답변 요청은 400")
    return fails == 0


if __name__ == "__main__":
    unit_checks()
    if len(sys.argv) > 1:
        sys.exit(0 if api_checks(sys.argv[1].rstrip("/"), int(sys.argv[2]) if len(sys.argv) > 2 else 20) else 1)
