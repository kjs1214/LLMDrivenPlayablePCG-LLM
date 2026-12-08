#!/usr/bin/env bash
# ============================================================
# 전체 파이프라인 실행.
#   bash run_all.sh                 전 단계를 순서대로
#   bash run_all.sh inputs          특정 단계만 (여러 개 나열 가능)
#   bash run_all.sh diagnose        환경 점검 (문제가 생기면 이것부터)
#   bash run_all.sh smoke           작은 모델로 vLLM 서빙이 되는지만 확인
# 단계: inputs → teacher → distill → student → student_full → eval_students → baseline → compare → merge → review
#   review       결과와 학습 데이터를 그림(review/gallery.html)과 분석 보고서(review/report.txt)로 모음 (GPU 불필요)
#   eval_fp8     (선택) 합친 학생 모델을 FP8로 올려 품질 하락 확인. merge 뒤에 따로 실행
# 사람이 쓴 평가 입력: data/eval_human.jsonl이 있으면 eval_students와 baseline에서 함께 평가한다 (형식은 README)
#   student      기본 버전 (모델은 갈림길 개수만, 좌표와 위험 구역은 코드)
#   student_full 학습 버전 (모델이 갈림길 좌표와 위험 구역까지 직접 출력)
# 한쪽만 하려면: bash run_all.sh inputs teacher distill student eval_students baseline compare merge
# ============================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source config.sh
source lib.sh
trap stop_vllm EXIT
URL="http://127.0.0.1:$PORT/v1"

step_diagnose() {    # 환경 점검: 문제가 생겼을 때 이 출력만 보면 원인을 좁힐 수 있다 (모델을 올리지 않아 금방 끝남)
  echo "--- GPU / 드라이버"; nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total --format=csv || echo "nvidia-smi 실행 실패"
  echo "--- 사용할 GPU 번호: $GPU_ID  |  메모리 비율: $GPU_UTIL  |  포트: $PORT"
  echo "--- serve 환경 (vLLM)"
  "$ENV_DIR/serve/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| torch가 요구하는 CUDA', torch.version.cuda, '| GPU 사용 가능', torch.cuda.is_available())" || echo "serve 환경에 문제가 있습니다 (00_setup_env.sh 다시 실행)"
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$ENV_DIR/serve/bin/python" -c "import torch; x = torch.zeros(1, device='cuda'); f, t = torch.cuda.mem_get_info(); print('GPU에 텐서 올리기 성공 | 비어 있는 메모리 %.1f / %.1f GiB' % (f / 2**30, t / 2**30))" || echo "GPU에 텐서를 올리지 못했습니다 (드라이버와 CUDA 빌드가 안 맞을 가능성이 큼: rm -rf envs && bash 00_setup_env.sh)"
  echo "--- train 환경"
  "$ENV_DIR/train/bin/python" -c "import torch, transformers, peft; print('torch', torch.__version__, '| GPU 사용 가능', torch.cuda.is_available(), '| transformers', transformers.__version__, '| peft', peft.__version__)" || echo "train 환경에 문제가 있습니다"
  echo "--- 디스크"; df -h "$KD_ROOT" "$HF_HOME" 2>/dev/null || true
  echo "--- 공유 메모리(/dev/shm)와 RAM"; (df -h /dev/shm 2>/dev/null | tail -n 1) || true; (free -g 2>/dev/null | head -n 2) || true
  echo "--- 받아 둔 모델 (HF_HOME=$HF_HOME)"; ls "$HF_HOME/hub" 2>/dev/null | grep -i "^models--" || echo "받아 둔 모델이 없습니다 (첫 실행 때 내려받습니다)"
  echo "--- 포트 $PORT 사용 여부"; (curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" > /dev/null && echo "이미 무언가 떠 있습니다 (다른 vLLM이 켜져 있을 수 있음)") || echo "비어 있음"
  echo "--- 인터넷 (모델 저장소 접속)"; (curl -s -m 8 -o /dev/null -w "huggingface.co 응답 코드 %{http_code}\n" https://huggingface.co) || echo "huggingface.co에 접속하지 못했습니다"
}

step_smoke() {       # 작은 모델(학생)로 vLLM이 뜨고 응답하는지만 확인 (큰 모델을 올리기 전에 서빙 자체가 되는지 본다)
  start_vllm "$STUDENT_MODEL"
  PY -c "
import common as C
c = C.make_client('$URL')
print('응답:', C.chat(c, '$STUDENT_MODEL', [{'role': 'user', 'content': '안녕'}], max_tokens=16)[0])
print('JSON 형식 지정 응답:', C.chat(c, '$STUDENT_MODEL', C.layout_messages({'id': 'smoke', 'dialogue': {'npc': '다음 구역은?', 'player': '구불구불한 숲길, 전투 두 번'}, 'answers': ['숲', '구불구불', '전투 두 번']}), C.LAYOUT_FORMAT)[0][:200])
"
  stop_vllm
  echo "서빙 확인 완료"
}

step_inputs() {      # 1) 교사 원본 모델로 사용자 발화를 만들어 seed/pool/eval 구성 + 튜닝 전 교사 평가
  start_vllm "$TEACHER_MODEL"
  PY 01_make_inputs.py --base_url "$URL" --model "$TEACHER_MODEL" --n_seed "$N_SEED" --n_pool "$N_POOL" --n_eval "$N_EVAL" \
    --focus "$FOCUS_ATTRS" --focus_boost "$FOCUS_BOOST"
  PY 04_eval.py --base_url "$URL" --model "$TEACHER_MODEL" --tag teacher_base
  stop_vllm
}

step_teacher() {     # 2) 소량 쌍 데이터로 교사 튜닝
  local extra=(); [ "$TEACHER_4BIT" = "1" ] && extra+=(--load_4bit)
  PY_TRAIN 02_train_lora.py --model "$TEACHER_MODEL" --data data/seed.jsonl --out runs/teacher \
    --epochs "$TEACHER_EPOCHS" --r "$LORA_R" --batch_size "$BATCH_SIZE" --grad_accum "$GRAD_ACCUM" ${extra[@]+"${extra[@]}"}
}

step_distill() {     # 3) 튜닝한 교사 평가 + 대량 생성 후 걸러서 증류 데이터 구성 (두 버전의 학습 데이터를 함께 만든다)
  start_vllm "$TEACHER_MODEL" --enable-lora --max-lora-rank 64 --lora-modules "teacher=$KD_ROOT/runs/teacher"
  PY 04_eval.py --base_url "$URL" --model teacher --tag teacher_tuned
  local extra=(); [ "$DISTILL_CLEAN_ONLY" = "1" ] && extra+=(--no_fixed)
  PY 03_teacher_generate.py --base_url "$URL" --model teacher --pool data/pool.jsonl --out data/distill.jsonl \
    --n_samples "$N_SAMPLES" --n_samples_focus "$N_SAMPLES_FOCUS" --focus "$FOCUS_ATTRS" ${extra[@]+"${extra[@]}"}
  stop_vllm
}

step_student() {     # 4) 기본 버전 학생 학습 (갈림길 개수까지만 출력, 갈림길 좌표와 위험 구역은 코드가 생성)
  PY_TRAIN 02_train_lora.py --model "$STUDENT_MODEL" --data data/distill.jsonl data/seed.jsonl --out runs/student \
    --epochs "$STUDENT_EPOCHS" --r "$LORA_R" --batch_size "$BATCH_SIZE" --grad_accum "$GRAD_ACCUM"
}

step_student_full() {   # 5) 학습 버전 학생 학습 (갈림길 좌표와 위험 구역까지 모델이 직접 출력)
  PY_TRAIN 02_train_lora.py --model "$STUDENT_MODEL" --data data/distill_full.jsonl data/seed_full.jsonl --out runs/student_full \
    --epochs "$STUDENT_EPOCHS" --r "$LORA_R" --batch_size "$BATCH_SIZE" --grad_accum "$GRAD_ACCUM" --max_len "$MAX_TRAIN_LEN"
}

step_eval_students() {   # 6) 두 학생을 한 서버에 올려 학습 전후 평가
  local mods=()
  [ -d runs/student ] && mods+=("student=$KD_ROOT/runs/student")
  [ -d runs/student_full ] && mods+=("student_full=$KD_ROOT/runs/student_full")
  if [ ${#mods[@]} -eq 0 ]; then echo "학습된 학생 모델이 없습니다. student 또는 student_full 단계를 먼저 실행하세요."; return 1; fi
  start_vllm "$STUDENT_MODEL" --enable-lora --max-lora-rank 64 --max-loras 2 --lora-modules "${mods[@]}"
  if [ -d runs/student ]; then
    PY 04_eval.py --base_url "$URL" --model "$STUDENT_MODEL" --tag student_base
    PY 04_eval.py --base_url "$URL" --model student --tag student_distilled
    if [ -f data/eval_human.jsonl ]; then
      PY 04_eval.py --base_url "$URL" --model student --tag student_distilled_human --eval data/eval_human.jsonl
    fi
  fi
  if [ -d runs/student_full ]; then
    PY 04_eval.py --base_url "$URL" --model "$STUDENT_MODEL" --tag student_base_full --full
    PY 04_eval.py --base_url "$URL" --model student_full --tag student_full --full
  fi
  stop_vllm
}

step_baseline() {    # 7) 지금 쓰는 모델(학습 없음) 평가: 두 버전 모두
  start_vllm "$BASELINE_MODEL"
  PY 04_eval.py --base_url "$URL" --model "$BASELINE_MODEL" --tag baseline_current
  PY 04_eval.py --base_url "$URL" --model "$BASELINE_MODEL" --tag baseline_current_full --full
  if [ -f data/eval_human.jsonl ]; then
    PY 04_eval.py --base_url "$URL" --model "$BASELINE_MODEL" --tag baseline_current_human --eval data/eval_human.jsonl
  fi
  stop_vllm
}

step_compare() {     # 8) 비교표 (FP8 결과가 있으면 함께, 사람이 쓴 입력의 결과는 따로)
  local tags=(baseline_current teacher_base teacher_tuned student_base student_distilled)
  [ -f results/student_fp8.json ] && tags+=(student_fp8)
  tags+=(baseline_current_full student_base_full student_full)
  PY 05_compare.py "${tags[@]}"
  if [ -f results/student_distilled_human.json ]; then
    PY 05_compare.py --out=summary_human.md baseline_current_human student_distilled_human
  fi
}

step_merge() {       # 9) 학생 어댑터를 합쳐 배포용 모델로 저장 (만든 버전만)
  [ -d runs/student ] && PY 06_merge_lora.py --base "$STUDENT_MODEL" --adapter runs/student --out runs/student_merged
  [ -d runs/student_full ] && PY 06_merge_lora.py --base "$STUDENT_MODEL" --adapter runs/student_full --out runs/student_full_merged
  echo "배포용 모델: $KD_ROOT/runs/student_merged (기본 버전), $KD_ROOT/runs/student_full_merged (학습 버전)"
}

step_eval_fp8() {    # (선택) 합친 기본 버전 학생을 FP8로 양자화해 올리고 같은 평가 입력으로 품질 하락 확인
  if [ ! -d runs/student_merged ]; then echo "runs/student_merged가 없습니다. merge 단계를 먼저 실행하세요."; return 1; fi
  start_vllm "$KD_ROOT/runs/student_merged" --quantization fp8 --served-model-name student_fp8
  PY 04_eval.py --base_url "$URL" --model student_fp8 --tag student_fp8
  stop_vllm
}

step_review() {      # 10) 결과 모음: 학습 데이터·모델 출력 그림(review/gallery.html, review/outputs.html)과 분석 보고서(review/report.txt)
  PY 07_review.py
}

STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=(inputs teacher distill student student_full eval_students baseline compare merge review)
for s in "${STEPS[@]}"; do
  echo; echo "================ $s ================"
  "step_$s"
done
echo; echo "요청한 단계를 마쳤습니다: ${STEPS[*]}"; [ -f results/summary.md ] && echo "비교표: results/summary.md" || true
