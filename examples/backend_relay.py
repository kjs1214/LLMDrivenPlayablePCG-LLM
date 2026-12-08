"""
백엔드 중계 예시. 언리얼이 보낸 본문을 LLM 서버로 그대로 넘기고, 받은 응답을 그대로 돌려준다.
실제 백엔드에 같은 방식으로 붙이면 되고, 백엔드 없이 연동을 시험할 때 이 파일만 띄워도 된다.

    언리얼 (BackendUrl 기본값 http://127.0.0.1:8000/generate-zone)
      → 이 중계 서버 (8000번 포트, /generate-zone)
      → LLM 서버 (LLM_URL, 기본 http://127.0.0.1:8100/generate-zone)

실행 (언리얼이 도는 PC에서):
    LLM_URL=http://<LLM 서버 주소>:8100/generate-zone python -m uvicorn backend_relay:app --host 127.0.0.1 --port 8000

요청·응답 본문은 건드리지 않는다. LLM 서버가 실패하면 그 상태 코드와 사유를 그대로 전달한다
(언리얼은 2xx가 아니면 실패로 처리하고 플레이어가 다시 시도할 수 있게 한다).
"""
import json
import os
import urllib.error
import urllib.request

from fastapi import FastAPI, Request
from fastapi.responses import Response

LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:8100/generate-zone")
TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "170"))   # 언리얼의 요청 제한 시간(180초)보다 조금 짧게

app = FastAPI(title="Zone backend relay (example)")


@app.post("/generate-zone")
async def generate_zone(request: Request):
    body = await request.body()                                  # {"dialogue": [{"speaker", "text"}, ...]}
    req = urllib.request.Request(LLM_URL, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return Response(content=r.read(), status_code=r.status, media_type="application/json")
    except urllib.error.HTTPError as e:                          # LLM 서버가 4xx/5xx를 돌려준 경우
        return Response(content=e.read(), status_code=e.code, media_type="application/json")
    except Exception as e:                                       # 연결 실패, 시간 초과
        detail = json.dumps({"detail": f"LLM 서버에 연결하지 못했습니다: {e}"}, ensure_ascii=False)
        return Response(content=detail, status_code=502, media_type="application/json")


@app.get("/health")
def health():
    return {"status": "running", "llm_url": LLM_URL}
