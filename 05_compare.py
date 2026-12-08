"""
5단계: 평가 결과 비교표. results/*.json을 모아 표로 출력하고 results/summary.md에 저장한다.

사용: python 05_compare.py            (results 폴더의 모든 결과)
      python 05_compare.py baseline_8b teacher_tuned student_4b   (순서 지정)
      python 05_compare.py --out=summary_human.md a b           (다른 파일 이름으로 저장)
"""
import json
import os
import sys

ROWS = [
    ("규칙 준수율 (보정 전)", "rule_valid_%"), ("전투 수 일치율", "count_match_%"), ("의도 반영률 (전체)", "intent_all_%"),
    ("보정 후 통과율", "after_fix_ok_%"), ("갈림길 배치 성공률 (기본 버전)", "branch_placed_%"), ("갈림길 규칙 준수율 (학습 버전)", "branch_valid_%"), ("평균 응답 시간 (초)", "latency_mean_s"), ("응답 시간 중앙값 (초)", "latency_median_s"),
    ("초당 생성 토큰", "tokens_per_s"),
]
ATTR_KO = {"theme": "테마", "tree": "나무 밀도", "rock": "바위 밀도", "grass": "풀 밀도", "shape": "길 모양",
           "width": "길 너비", "branch": "갈림길 수", "count": "전투 수", "danger": "위험 구역 수", "size": "전투 크기", "pacing": "전투 배치"}


def main():
    d = "results"
    out = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--out=")), "summary.md")
    names = [a for a in sys.argv[1:] if not a.startswith("--out=")]
    tags = [t for t in names if os.path.exists(f"{d}/{t}.json")] or sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))
    res = {t: json.load(open(f"{d}/{t}.json", encoding="utf-8"))["summary"] for t in tags}
    lines = ["| 지표 | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
    for name, key in ROWS:
        lines.append(f"| {name} | " + " | ".join(str("-" if res[t].get(key) is None else res[t].get(key)) for t in tags) + " |")
    lines.append("| **속성별 반영률** |" + " |" * len(tags))
    for k, ko in ATTR_KO.items():
        if any(k in res[t]["intent_by_attr_%"] for t in tags):
            lines.append(f"| {ko} | " + " | ".join(str(res[t]["intent_by_attr_%"].get(k, "-")) for t in tags) + " |")
    lines.append("\n평가 입력 " + ", ".join(sorted({f"{res[t]['n']}건" for t in tags})) + ", 비율은 %")
    if any(res[t].get("with_attrs_n") is not None and res[t]["with_attrs_n"] < res[t]["n"] for t in tags):
        lines.append("속성이 없는 입력(사람이 쓴 발화 등)은 의도 반영률을 재지 않고 규칙과 보정 후 통과만 본다.")
    lines.append("기본 버전(code)의 규칙 준수율은 메인 길과 구역(전투·위험 구역)만 본 값이고, 학습 버전(full)은 모델이 직접 만든 갈림길의 규칙까지 포함한 값이다.")
    lines.append("버전: " + ", ".join(f"{t}={res[t].get('version', 'code')}" for t in tags))
    text = "\n".join(lines)
    print(text)
    with open(f"{d}/{out}", "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
