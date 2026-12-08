#!/usr/bin/env bash
# vLLM 서버를 띄우고 끄는 함수. run_all.sh가 불러서 쓴다.

PY_TRAIN() { CUDA_VISIBLE_DEVICES="$GPU_ID" "$ENV_DIR/train/bin/python" "$@"; }
PY() { "$ENV_DIR/train/bin/python" "$@"; }

show_vllm_error() {   # 실패 원인은 보통 로그 중간에 있다. 맨 끝 30줄이 아니라 원인이 있는 부분을 찾아서 보여준다.
  local log="$LOG_DIR/vllm.log"
  echo "================ vLLM 시작 실패: 원인 찾기 ================"
  echo "[1] 원인으로 보이는 줄"
  grep -n -E "ERROR|Error:|error:|Exception|CUDA|out of memory|OutOfMemory|No space|Free memory|KV cache|max seq len|shm|Killed|driver|Address already in use|No such file|Connection|401|403" "$log" \
    | grep -v -E "Engine core initialization failed|otel.py|sync_wrapper" | head -n 30 || true
  local first; first="$(grep -n -m1 -E "Traceback|ERROR" "$log" | cut -d: -f1 || true)"
  if [ -n "$first" ]; then
    echo "[2] 로그에서 처음 나온 오류 부분 (${first}번째 줄부터 60줄)"
    sed -n "${first},$((first + 60))p" "$log" || true
  else
    echo "[2] 오류 표시가 없어 로그 앞부분 40줄을 보여줍니다"; head -n 40 "$log" || true
  fi
  echo "[3] GPU 상태"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv 2>/dev/null || true
  echo "[4] 전체 로그 파일: $log  (환경 점검: bash run_all.sh diagnose)"
  echo "==========================================================="
}

start_vllm() {   # 사용: start_vllm <모델> [vllm 추가 인자...]
  local model="$1"; shift
  stop_vllm
  echo "[vLLM] $model 시작 (GPU $GPU_ID, 로그: $LOG_DIR/vllm.log)"
  (nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader -i "$GPU_ID" 2>/dev/null | sed 's/^/[vLLM] 시작 전 GPU 메모리 (번호, 사용 중, 전체): /') || true
  CUDA_VISIBLE_DEVICES="$GPU_ID" nohup "$ENV_DIR/serve/bin/vllm" serve "$model" \
    --port "$PORT" --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_UTIL" "$@" \
    > "$LOG_DIR/vllm.log" 2>&1 &
  echo $! > "$LOG_DIR/vllm.pid"
  for _ in $(seq 1 360); do                       # 최대 30분 대기 (첫 실행은 모델 다운로드 포함)
    if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then echo "[vLLM] 준비 완료"; return 0; fi
    if ! kill -0 "$(cat "$LOG_DIR/vllm.pid")" 2>/dev/null; then show_vllm_error; return 1; fi
    sleep 5
  done
  echo "[vLLM] 30분 안에 준비되지 않았습니다."; show_vllm_error; return 1
}

stop_vllm() {
  if [ -f "$LOG_DIR/vllm.pid" ]; then
    local pid; pid="$(cat "$LOG_DIR/vllm.pid")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "[vLLM] 종료 (pid $pid)"
      # 아래 명령들은 이미 꺼진 프로세스에 대해 실패 코드를 돌려주는데, 그게 정상이므로 실패로 취급하지 않는다
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done   # 스스로 정리하고 꺼질 시간을 준다
      pkill -P "$pid" 2>/dev/null || true
      kill -9 "$pid" 2>/dev/null || true
      sleep 8                                     # GPU 메모리가 풀릴 때까지 잠시 대기
    fi
    rm -f "$LOG_DIR/vllm.pid"
  fi
}
