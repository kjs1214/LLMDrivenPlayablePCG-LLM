#!/usr/bin/env bash
# ============================================================
# 설정 파일. 서버에 맞게 이 파일만 고치면 된다.
# ============================================================

# --- 경로 -----------------------------------------------------
export KD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # 이 폴더
export ENV_DIR="$KD_ROOT/envs"                                   # 가상환경이 만들어질 곳
export HF_HOME="${HF_HOME:-$KD_ROOT/hf_cache}"                   # 모델 저장 위치 (용량 큰 디스크로 바꿔도 됨)
export LOG_DIR="$KD_ROOT/logs"

# --- GPU ------------------------------------------------------
export GPU_ID="${GPU_ID:-0}"            # 사용할 GPU 번호 (nvidia-smi 기준)
export GPU_UTIL="${GPU_UTIL:-0.90}"     # vLLM이 잡을 GPU 메모리 비율
export PORT="${PORT:-8000}"             # vLLM 포트
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

# --- 모델 -----------------------------------------------------
export TEACHER_MODEL="${TEACHER_MODEL:-Qwen/Qwen3-14B}"   # 교사
export STUDENT_MODEL="${STUDENT_MODEL:-Qwen/Qwen3-4B}"    # 학생 (12GB에 올릴 모델)
export BASELINE_MODEL="${BASELINE_MODEL:-Qwen/Qwen3-8B}"  # 비교 기준 (지금 쓰는 모델)

# --- 데이터 규모 ----------------------------------------------
export N_SEED="${N_SEED:-300}"          # 교사 튜닝용 소량 쌍 데이터
export N_POOL="${N_POOL:-2500}"         # 교사가 생성할 입력 수
export N_EVAL="${N_EVAL:-150}"          # 평가 입력 수

# --- 학습 -----------------------------------------------------
export LORA_R="${LORA_R:-16}"
export TEACHER_EPOCHS="${TEACHER_EPOCHS:-3}"
export STUDENT_EPOCHS="${STUDENT_EPOCHS:-3}"
export MAX_TRAIN_LEN="${MAX_TRAIN_LEN:-6144}"   # 학습 버전은 프롬프트와 정답이 길어서 한도를 넉넉히 둔다
export BATCH_SIZE="${BATCH_SIZE:-2}"
export GRAD_ACCUM="${GRAD_ACCUM:-8}"
export TEACHER_4BIT="${TEACHER_4BIT:-0}"   # 1이면 교사를 4비트로 불러와 학습 (GPU 메모리가 48GB보다 작을 때)
export DISTILL_CLEAN_ONLY="${DISTILL_CLEAN_ONLY:-0}"   # 1이면 보정 없이 통과한 교사 응답만 학습에 사용 (보정 없는 모델을 목표로 할 때)

# --- 교사가 자주 틀리는 속성 보강 -------------------------------
export FOCUS_ATTRS="${FOCUS_ATTRS:-shape,size,pacing}"   # 길 모양, 전투 크기, 전투 배치: seed·pool에서 더 자주 언급하고 교사에게 시도를 더 준다 (빈 값이면 끔)
export FOCUS_BOOST="${FOCUS_BOOST:-1.5}"                 # 언급 확률 배수 (최대 0.95). eval 분포는 바꾸지 않는다
export N_SAMPLES="${N_SAMPLES:-2}"                       # 교사가 입력 하나당 생성하는 횟수
export N_SAMPLES_FOCUS="${N_SAMPLES_FOCUS:-4}"           # FOCUS_ATTRS를 언급한 입력의 생성 횟수

# --- 서빙 -----------------------------------------------------
# vLLM의 FlashInfer 샘플러는 처음 쓸 때 커널을 ninja와 nvcc로 컴파일한다. 둘이 없는 이미지(VESSL 기본 이미지 등)에서는
# vLLM이 시작하다 죽으므로 기본으로 끈다 (PyTorch 기본 샘플러 사용). 손으로 vllm serve를 띄울 때도 이 값을 앞에 붙인다.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

mkdir -p "$LOG_DIR" "$HF_HOME"
