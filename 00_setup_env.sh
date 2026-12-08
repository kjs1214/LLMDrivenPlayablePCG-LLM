#!/usr/bin/env bash
# ============================================================
# 0단계: 환경 구성. 새 서버에서 한 번만 실행한다.
#   - 가상환경 두 개: serve(vLLM 서빙), train(학습·데이터 생성·평가·Gradio 앱)
#   - 모델 미리 받기 (교사, 학생, 비교 기준)
# 사용: bash 00_setup_env.sh           (모델까지 받기)
#       bash 00_setup_env.sh --no-download
# ============================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

echo "== GPU 확인 =="
if ! command -v nvidia-smi > /dev/null; then echo "nvidia-smi가 없습니다. GPU 드라이버를 먼저 확인하세요."; exit 1; fi
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
echo "== 디스크 여유 (모델 3개에 약 60GB 필요) =="
df -h "$KD_ROOT" | tail -n 1

echo "== uv 설치 (파이썬 버전과 패키지 관리 도구) =="
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv > /dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
uv --version

mkdir -p "$ENV_DIR"
echo "== serve 환경 (vLLM) =="
[ -d "$ENV_DIR/serve" ] || uv venv --python 3.11 "$ENV_DIR/serve"
# --torch-backend=auto: 서버의 NVIDIA 드라이버에 맞는 CUDA 빌드를 uv가 골라 설치한다 (안 맞으면 vLLM이 시작하다가 죽는다)
uv pip install --python "$ENV_DIR/serve/bin/python" vllm --torch-backend=auto

echo "== train 환경 (학습, 데이터 생성, 평가, Gradio 앱) =="
[ -d "$ENV_DIR/train" ] || uv venv --python 3.11 "$ENV_DIR/train"
uv pip install --python "$ENV_DIR/train/bin/python" torch transformers peft accelerate bitsandbytes sentencepiece \
  huggingface_hub openai gradio matplotlib --torch-backend=auto

echo "== 설치 확인 =="
"$ENV_DIR/serve/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
"$ENV_DIR/train/bin/python" -c "import torch, transformers, peft; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| transformers', transformers.__version__, '| peft', peft.__version__)"

if [ "${1:-}" != "--no-download" ]; then
  echo "== 모델 받기 (HF_HOME=$HF_HOME) =="
  for m in "$TEACHER_MODEL" "$STUDENT_MODEL" "$BASELINE_MODEL"; do
    echo "-- $m"
    "$ENV_DIR/train/bin/python" -c "from huggingface_hub import snapshot_download; snapshot_download('$m')"
  done
fi
echo "환경 구성 완료. 다음: bash run_all.sh"
