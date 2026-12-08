"""데이터 생성·평가 스크립트가 같이 쓰는 함수들."""
import json
import os
import time
import zlib

from openai import OpenAI

import pcg_core as core

SYSTEM = core.build_system(core.COMBAT_GAP_MAX)
LAYOUT_FORMAT = {"type": "json_schema", "json_schema": {"name": "level_layout", "schema": core.SCHEMA}}
# 학습 버전: 모델이 갈림길 좌표와 위험 구역까지 직접 출력
SYSTEM_FULL = core.build_system(core.COMBAT_GAP_MAX, True)
LAYOUT_FORMAT_FULL = {"type": "json_schema", "json_schema": {"name": "level_layout_full", "schema": core.SCHEMA_FULL}}


def make_client(base_url):
    return OpenAI(base_url=base_url, api_key="EMPTY", timeout=300)


def chat(client, model, messages, response_format=None, temperature=0.0, seed=None, max_tokens=1800, retries=3):
    """vLLM(OpenAI 호환) 호출. (응답 문자열, 소요 시간(초), 생성 토큰 수)를 돌려준다."""
    last = None
    for attempt in range(retries):
        try:
            t0 = time.time()
            kw = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens,
                      extra_body={"chat_template_kwargs": {"enable_thinking": False}})   # Qwen3의 thinking 끄기
            if response_format is not None:
                kw["response_format"] = response_format
            if seed is not None:
                kw["seed"] = seed
            resp = client.chat.completions.create(**kw)
            return resp.choices[0].message.content, time.time() - t0, resp.usage.completion_tokens
        except Exception as e:  # 일시적인 오류는 잠깐 쉬었다가 다시 시도
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"LLM 호출 실패: {last}")


def pick_format(item_id):
    """항목마다 입력 형식(대화 / 질문 3개 답변)을 고정적으로 정한다."""
    return "dialogue" if zlib.crc32(item_id.encode()) % 2 == 0 else "answers"


def user_message(item, fmt=None):
    if fmt is None:                                    # 두 형식이 다 있으면 항목마다 고정적으로 고르고, 하나뿐이면 그것을 쓴다
        has_d, has_a = bool(item.get("dialogue")), bool(item.get("answers"))
        fmt = pick_format(item["id"]) if (has_d and has_a) else ("dialogue" if has_d else "answers")
    if fmt == "dialogue":
        d = item["dialogue"]
        if isinstance(d, list):                        # 여러 턴 대화: [{"speaker": "npc"|"player", "text": ...}, ...]
            return core.dialogue_request(d)
        return core.dialogue_request([{"speaker": "npc", "text": d["npc"]}, {"speaker": "player", "text": d["player"]}])
    return core.build_request((list(item["answers"]) + ["", "", ""])[:3])


def layout_messages(item, fmt=None, full=False):
    return [{"role": "system", "content": SYSTEM_FULL if full else SYSTEM}, {"role": "user", "content": user_message(item, fmt)}]


def item_seed(item_id):
    """항목마다 고정된 seed (갈림길 생성 등 재현 가능한 무작위에 사용)."""
    return zlib.crc32(("seed:" + item_id).encode()) % (2**31)


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(dumps(r) + "\n")
