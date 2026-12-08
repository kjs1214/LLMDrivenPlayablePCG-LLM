"""
LLM Zone 생성 API. 언리얼 클라이언트(PCGZoneController)의 요청·응답 형식과 그대로 맞춘다.
app.py와 같은 폴더에서 실행하며, app.py의 프롬프트·LLM 호출·검증·보정을 그대로 재사용한다 (app.py는 수정하지 않는다).

실행 (vLLM이 떠 있는 상태에서):
    envs/train/bin/python -m uvicorn api:api --host 0.0.0.0 --port 8100

요청 (언리얼이 BackendUrl로 보내는 본문과 같다)
    POST /generate-zone          (언리얼 기본 경로)   ·   POST /llm/generate-zone   (예전 경로, 같은 동작)
    {"dialogue": [{"speaker": "npc", "text": "..."}, {"speaker": "player", "text": "..."}, ...]}

응답 (봉투 없는 Zone JSON, 언리얼 ApplyZoneJsonString이 읽는 필드만)
    {"theme", "base_environment": {tree_density, rock_density, grass_density},
     "main_path": {path_type, path_width, normalized_points}, "areas": [...], "branch_paths": [...]}
    실패하면 4xx/5xx와 {"detail": 사유}. 언리얼은 2xx가 아니면 실패로 처리하고 재시도를 허용한다.

백엔드가 중간에 있다면: 언리얼에서 받은 본문을 그대로 이 주소로 넘기고, 받은 응답 본문을 그대로 돌려주면 된다.
언리얼이 직접 부른다면: PCGZoneController의 BackendUrl을 http://<이 서버 주소>:8100/generate-zone 으로 바꾼다.

환경변수 (선택)
    PCG_GEN_MODE     code(기본, 갈림길은 코드가 배치) / model(학습 버전: 모델이 갈림길 좌표까지 출력)
    PCG_FORCE_THEME  응답의 theme을 이 값으로 고정 (기본 forest). 빈 값이면 모델이 고른 테마를 그대로 보낸다
    PCG_RETRIES      LLM 호출이나 계약 검사가 실패했을 때 다시 생성하는 횟수 (기본 1)
    PCG_FALLBACK     1이면 끝까지 실패했을 때 코드가 만든 기본 맵을 대신 돌려준다 (기본 0: 502로 실패를 알림)
    VLLM_URL, MODEL  app.py와 같다 (기본 http://localhost:8000/v1, 떠 있는 모델 자동 감지)
"""
import copy
import os
import random
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import app as core            # 프롬프트, LLM 호출, 검증, 보정
import unreal_contract as UC  # 언리얼 파서와 같은 조건의 검사·정리

GEN_MODE = os.environ.get("PCG_GEN_MODE", "code")
FORCE_THEME = os.environ.get("PCG_FORCE_THEME", "forest").strip() or None
RETRIES = max(0, int(os.environ.get("PCG_RETRIES", "1")))
FALLBACK = os.environ.get("PCG_FALLBACK", "0") == "1"


class Turn(BaseModel):
    speaker: str
    text: str


class GenerateRequest(BaseModel):
    dialogue: Optional[List[Turn]] = None    # 언리얼이 보내는 대화 (npc 질문과 player 답변이 번갈아 온다)
    answers: Optional[List[str]] = None      # 테스트 앱과 같은 질문 3개 답변 (둘 중 하나)
    seed: Optional[int] = None
    temperature: float = 0.8
    force_theme: Optional[str] = FORCE_THEME  # null이면 모델이 고른 테마 유지
    branch_mode: str = "rejoin"              # 갈림길 형태: rejoin(메인 길에 다시 합류) / deadend(막다른 길) / mix
    gen_mode: str = GEN_MODE
    use_fix: bool = True                     # False면 보정 없이 모델 출력 그대로 (기본 버전에서는 갈림길이 생기지 않는다)


api = FastAPI(title="LLM Zone Generator")


def dialogue_request(dialogue: List[Turn]) -> str:
    lines = [
        "아래 NPC와 플레이어의 대화를 바탕으로 다음 구역의 레벨 레이아웃 JSON을 만들어라.",
        "플레이어의 말에서 환경(테마, 나무·바위·풀), 길 모양, 전투 흐름을 읽어내고, "
        "언급되지 않은 부분은 자유롭게 정해라.\n",
    ]
    for t in dialogue:
        who = "NPC" if t.speaker.strip().lower() == "npc" else "Player"
        lines.append(f"[{who}] {t.text.strip()}")
    return "\n".join(lines)


def generate_once(request_text, req, seed):
    """LLM을 한 번 불러 보정까지 마친다. (최종 데이터, 보정 전 규칙 위반, 보정 내역)"""
    gap = core.COMBAT_GAP_MAX
    full = req.gen_mode == "model"
    messages = [{"role": "system", "content": core.build_system(gap, full)},
                {"role": "user", "content": request_text}]
    data = core.ask(messages, req.temperature, seed, full)

    # 테스트 앱의 on_generate()와 같은 처리
    raw_errors = core.validate(core.finalize(data) if full else {k: v for k, v in data.items() if k != "combat_count"}, gap)
    if full and req.use_fix:          # 학습 버전: 모델이 만든 갈림길이 규칙에 맞으면 그대로, 아니면 그 부분만 코드가 다시 생성
        data, fixes = core._fix_full(data, seed, gap, "모델이 정함", req.branch_mode)
    elif full:
        fixes = core._raw_notes(data, 0)
        data = core.finalize(data)
    elif req.use_fix:                 # 기본 버전: 보정 → 전투 배치 → 재보정 → 갈림길 생성
        fixes = core.fix_code(data, seed, gap, "모델이 정함", req.branch_mode)
    else:
        fixes = core._raw_notes(data, 0)
    return data, raw_errors, fixes


def fallback_zone(seed):
    """LLM 없이 코드만으로 규칙에 맞는 기본 맵을 만든다 (속성을 무작위로 뽑아 생성)."""
    import attributes as A
    rng = random.Random(seed)
    for _ in range(30):
        layout = A.build_layout(A.sample_attrs(rng), rng)
        if layout is not None:
            data = copy.deepcopy(layout)
            core.fix_code(data, seed, core.COMBAT_GAP_MAX, "모델이 정함", "rejoin")
            return data
    raise RuntimeError("기본 맵 생성 실패")


@api.get("/health")
def health():
    return {"status": "running", "model": core.MODEL, "gen_mode": GEN_MODE, "force_theme": FORCE_THEME,
            "retries": RETRIES, "fallback": FALLBACK}


@api.post("/generate-zone")          # 언리얼 BackendUrl의 기본 경로
@api.post("/llm/generate-zone")      # 예전 경로 (같은 동작)
def generate_zone(req: GenerateRequest):
    if req.dialogue:
        if not any(t.speaker.strip().lower() != "npc" and t.text.strip() for t in req.dialogue):
            raise HTTPException(status_code=400, detail="dialogue에 플레이어의 답변이 없습니다.")
        request_text = dialogue_request(req.dialogue)
        answers = [f"{t.speaker}: {t.text}" for t in req.dialogue]
    elif req.answers:
        answers = (list(req.answers) + ["", "", ""])[:3]
        request_text = core.build_request(answers)
    else:
        raise HTTPException(status_code=400, detail="dialogue 또는 answers 중 하나가 필요합니다.")

    seed = req.seed if req.seed is not None else random.randint(0, 2**31 - 1)
    zone, raw_errors, fixes, problems, used_fallback = None, [], [], [], False
    for attempt in range(1 + RETRIES):
        try:
            data, raw_errors, fixes = generate_once(request_text, req, seed + attempt)
            if req.force_theme:
                data["theme"] = req.force_theme
            zone, notes = UC.clean(data)            # 언리얼이 읽는 필드만 남기고, 파서가 거부할 부분을 정리
            fixes = list(fixes) + notes
            break
        except Exception as e:                      # LLM 호출 실패, JSON 깨짐, 계약을 맞출 수 없는 출력
            problems.append(f"{attempt + 1}번째 시도: {type(e).__name__}: {e}")

    if zone is None and FALLBACK:
        try:
            zone, notes = UC.clean(fallback_zone(seed))
            if req.force_theme:
                zone["theme"] = req.force_theme
            fixes, used_fallback = ["LLM 생성 실패로 코드가 만든 기본 맵을 사용"] + notes, True
        except Exception as e:
            problems.append(f"기본 맵: {type(e).__name__}: {e}")
    if zone is None:
        core.log("api_failed", {"session": "api", "answers": answers, "seed": seed}, request=request_text, problems=problems)
        raise HTTPException(status_code=502, detail="Zone 생성 실패: " + " | ".join(problems))

    errors = core.validate(zone, core.COMBAT_GAP_MAX)
    core.log("api_generate", {"session": "api", "answers": answers, "seed": seed},
             request=request_text, temperature=req.temperature, output=zone,
             raw_errors=raw_errors, fixes=fixes, errors=errors, problems=problems, fallback=used_fallback)

    # 본문은 Zone JSON 그대로, 부가 정보는 헤더로
    return JSONResponse(content=zone, headers={
        "X-Seed": str(seed),
        "X-Attempts": str(len(problems) + (0 if used_fallback else 1)),
        "X-Fallback": "1" if used_fallback else "0",
        "X-Fix-Count": str(len(fixes)),
        "X-Remaining-Errors": str(len(errors)),
    })
