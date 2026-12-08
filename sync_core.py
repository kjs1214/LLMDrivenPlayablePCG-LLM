"""
app.py의 핵심 로직(상수, 스키마, 프롬프트, 기하, 검증, 보정, 갈림길, 전투 배치, 변주)을 pcg_core.py로 복사한다.
app.py의 규칙을 바꿨을 때 실행한다:  python sync_core.py app.py
"""
import sys

HEAD = '''"""
레벨 레이아웃 핵심 로직 (app.py에서 UI와 LLM 호출을 뺀 부분). sync_core.py가 자동으로 만든 파일이므로 직접 고치지 않는다.
스키마, 시스템 프롬프트, 기하 계산, 필수 규칙 검증(validate), 자동 보정(auto_fix), 갈림길 생성을 담고 있어
데이터 생성·학습·평가 스크립트가 Gradio나 vLLM 없이도 같은 규칙을 쓸 수 있다.
"""
import copy
import json
import math
import random

'''

TAIL = '''

# ================================================================ 요청문 구성
def build_request(answers):
    """질문 3개 답변 → 요청문 (Gradio 테스트 앱과 같은 형식)"""
    lines = ["아래 질문과 답변을 바탕으로 레벨 레이아웃 JSON을 만들어라.\\n"]
    for (q, _, fields, hint), a in zip(QUESTIONS, answers):
        lines.append(f"[질문] {q}")
        lines.append(f"[관련 필드] {fields}")
        lines.append(f"[답변] {a if a else '(답변 없음) ' + hint}\\n")
    return "\\n".join(lines)


def dialogue_request(dialogue):
    """[{speaker, text}] 대화 → 요청문 (api.py와 같은 형식)"""
    lines = [
        "아래 NPC와 플레이어의 대화를 바탕으로 다음 구역의 레벨 레이아웃 JSON을 만들어라.",
        "플레이어의 말에서 환경(테마, 나무·바위·풀), 길 모양, 전투 흐름을 읽어내고, "
        "언급되지 않은 부분은 자유롭게 정해라.\\n",
    ]
    for t in dialogue:
        who = "NPC" if str(t["speaker"]).strip().lower() == "npc" else "Player"
        lines.append(f"[{who}] {t['text']}")
    return "\\n".join(lines)

'''


def main():
    src = open(sys.argv[1] if len(sys.argv) > 1 else "app.py", encoding="utf-8").read()
    start = src.index("# 범위 상수")
    end = src.index("# ================================================================ LLM 호출")
    open("pcg_core.py", "w", encoding="utf-8").write(HEAD + src[start:end].rstrip() + "\n" + TAIL)
    print("pcg_core.py 갱신 완료")


if __name__ == "__main__":
    main()
