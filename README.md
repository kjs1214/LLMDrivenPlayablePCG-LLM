### 건국대학교 컴퓨터공학부 졸업프로젝트 1팀 결과물

# 지식 증류 파이프라인 (LLM-Driven PCG)

큰 모델(교사)이 만든 레이아웃 JSON을 작은 모델(학생)이 학습하는 시퀀스 수준 지식 증류를
환경 구성부터 평가, 배포용 모델 저장까지 한 번에 실행하는 스크립트 묶음입니다.

```
속성 샘플링 ─→ 발화 작성(LLM) ─→ seed(소량 쌍 데이터) ─→ 교사 튜닝
                    │                                        │
                    └─→ pool(대량 입력) ─→ 교사 생성 ─→ 규칙·의도 검사 ─→ 증류 데이터 ─→ 학생 학습
                    └─→ eval(평가 입력) ─────────────────────────────────→ 모델별 비교표
```

기본 설정은 교사 Qwen3-14B, 학생 Qwen3-4B, 비교 기준 Qwen3-8B(지금 쓰는 모델)입니다.

## 이번 버전에서 바뀐 것 (2026-11-19)

| 바뀐 곳 | 내용 | 이유 |
|---|---|---|
| `app.py` → `pcg_core.py` | 갈림길을 다 못 놓으면 메인 길의 가장 긴 구간 가운데에 점을 넣고 다시 놓는다 (일직선 위의 점이라 길 모양은 그대로) | 갈림길은 메인 길의 꺾이는 점에서만 시작해서, 꺾임점이 적은 곧은 길에는 자리가 없었다. 학생의 배치 성공률이 68.4%까지 떨어진 원인 |
| `app.py` → `pcg_core.py` | 시스템 프롬프트에 위험 구역끼리도 겹치지 않는다는 것과 겹침의 기준(두 원의 중심 거리 > 반지름의 합)을 적음 | 학생의 보정 전 규칙 위반 38건 중 29건이 위험 구역 겹침 |
| `01_make_inputs.py` | 목표 수를 못 채우면 부족한 만큼 요청을 더 보냄 (최대 3번) | 지난 실행에서 seed 243/300, pool 1,892/2,500, eval 113/150만 채움 |
| `01_make_inputs.py`, `attributes.py` | seed와 pool에서 `FOCUS_ATTRS`(기본 길 모양, 전투 크기, 전투 배치)를 더 자주 언급. eval 분포는 그대로 | 교사가 자주 틀려 거절되는 속성이 증류 데이터에서 빠지는 쏠림을 줄인다 |
| `01_make_inputs.py`, `03_teacher_generate.py` | 기본 버전 정답은 앱의 후처리에서 갈림길이 실제로 다 놓이는 레이아웃만 채택 (거절 이유 `branch_place`) | 놓을 수 없는 레이아웃을 정답으로 배우지 않게 |
| `03_teacher_generate.py` | `FOCUS_ATTRS`를 언급한 입력은 `N_SAMPLES_FOCUS`번(기본 4)까지 생성 | 위와 같은 이유 |
| `03_teacher_generate.py` | 거절된 출력(`distill_rejected.jsonl`)과 같은 입력의 채택·거절 쌍(`dpo_pairs.jsonl`)을 저장 | 나중에 DPO 등에 쓰기 위한 준비. 학습은 평가를 바로 세운 뒤에 한다 |
| `04_eval.py` | 문항별로 모델 출력(원본과 보정 후)과 보정 내역을 저장. 속성이 없는 입력도 평가 (규칙과 보정 후 통과만) | 학생 출력을 눈으로 보고, 사람이 쓴 발화로도 평가하기 위해 |
| `common.py` | 대화 형식만 있거나 답변 형식만 있는 입력, 여러 턴 대화도 처리 | 사람이 쓴 평가 입력 |
| `07_review.py`, `run_all.sh review` | 결과 모음 단계 추가 | 위 내용을 한 번에 확인 |
| `config.sh` | `VLLM_USE_FLASHINFER_SAMPLER=0`을 기본값으로 | `ninja`와 `nvcc`가 없는 이미지에서 vLLM이 시작하다 죽던 문제 |

프롬프트가 바뀌었으므로 학생은 처음부터(`inputs`부터) 다시 만들어야 한다. 예전 학생을 새 코드로 평가하면 학습 때와 조금 다른 프롬프트를 보게 된다.

### 사람이 쓴 평가 입력

`data/eval_human.jsonl`을 만들어 두면 `eval_students`와 `baseline` 단계에서 함께 평가하고 `results/summary_human.md`에 따로 정리한다. 한 줄에 하나씩, 아래 세 형식 중 아무거나 쓴다. `attrs`가 없으면 의도 반영률은 재지 않고 규칙과 보정 후 통과만 본다. 예시는 `examples/eval_human.example.jsonl`에 있다.

```json
{"id": "human-001", "dialogue": {"npc": "다음 구역은 어떤 곳일 것 같아?", "player": "눈 덮인 좁은 길이 구불구불 이어지고, 끝에 큰 싸움 한 번"}}
{"id": "human-002", "dialogue": [{"speaker": "npc", "text": "이 앞에는 뭐가 있을까?"}, {"speaker": "player", "text": "곧게 뻗은 넓은 사막길, 샛길 두 개"}]}
{"id": "human-003", "answers": ["풀이 무성한 초원", "완만하게 휘는 길", "전투 두 번, 뒤로 갈수록 커짐"]}
```

## 언리얼·백엔드 연동 (`api.py`)

`api.py`는 언리얼 클라이언트(`PCGZoneController`)가 보내는 요청과 읽는 응답에 그대로 맞춘 LLM 서버다.

| | 내용 |
|---|---|
| 요청 | `POST /generate-zone` (언리얼 `BackendUrl`의 기본 경로와 같다. 예전 경로 `/llm/generate-zone`도 같은 동작) |
| 요청 본문 | `{"dialogue": [{"speaker": "npc", "text": ...}, {"speaker": "player", "text": ...}, ...]}` 질문·답변 쌍이 몇 개든 된다 |
| 응답 본문 | 봉투 없는 Zone JSON. `theme`, `base_environment`(tree/rock/grass_density), `main_path`, `areas`, `branch_paths`만 담는다 |
| 실패 | 2xx가 아닌 코드와 `{"detail": 사유}`. 언리얼은 실패로 처리하고 플레이어가 다시 시도할 수 있게 한다 |

응답은 내보내기 직전에 `unreal_contract.py`로 한 번 더 정리한다. 언리얼 파서(`ApplyZoneJsonString`)와 같은 조건을 파이썬으로 옮긴 것으로, 언리얼이 읽지 않는 필드를 빼고, 응답 전체가 거부되는 경우(점이 2개 미만이거나 좌표가 0~1을 벗어난 갈림길 등)를 고치며, spawn과 goal이 하나씩 있는지 확인한다. 갈림길 종류는 언리얼이 아는 `shortcut`/`branch`로만 내보낸다.

```bash
# LLM 서버 (vLLM이 떠 있는 상태에서)
envs/train/bin/python -m uvicorn api:api --host 0.0.0.0 --port 8100

# 점검: 계약 단위 검사 + 언리얼과 같은 본문으로 30번 요청해 응답이 전부 통과하는지
envs/train/bin/python tests/check_unreal_api.py http://127.0.0.1:8100 30
curl -X POST localhost:8100/generate-zone -H "Content-Type: application/json" -d @examples/unreal_request.json
```

연결 방법은 둘 중 하나다.

- **백엔드를 거치는 경우**: 백엔드가 언리얼에서 받은 본문을 그대로 `http://<LLM 서버>:8100/generate-zone`으로 넘기고, 받은 응답 본문을 그대로 돌려준다. `examples/backend_relay.py`가 그 예시이고, 백엔드 없이 시험할 때 이 파일만 띄워도 된다.
- **언리얼이 직접 부르는 경우**: 에디터에서 `PCGZoneController`의 `Backend Url`을 `http://<LLM 서버>:8100/generate-zone`으로 바꾼다.

| 환경변수 | 기본 | 내용 |
|---|---|---|
| `PCG_FORCE_THEME` | `forest` | 응답의 테마를 고정. 빈 값이면 모델이 고른 테마(forest/grassland/desert/snow)를 그대로 보낸다 |
| `PCG_RETRIES` | `1` | LLM 호출이나 계약 검사가 실패하면 다시 생성하는 횟수 |
| `PCG_FALLBACK` | `0` | `1`이면 끝까지 실패했을 때 코드가 만든 기본 맵을 대신 보낸다 (응답 헤더 `X-Fallback: 1`) |
| `PCG_GEN_MODE` | `code` | `model`이면 학습 버전(모델이 갈림길 좌표까지 출력) |

vLLM과 백엔드를 같은 PC에서 띄우면 둘 다 8000번 포트를 쓰려 하니, vLLM을 `--port 8001`로 띄우고 `VLLM_URL=http://localhost:8001/v1`을 주고 `api.py`를 실행한다.

## 두 가지 버전

갈림길 좌표를 누가 만드느냐에 따라 학생 모델을 두 가지로 학습합니다. 교사 튜닝과 교사 생성은 한 번만 하고, 그 결과로 두 버전의 학습 데이터를 함께 만듭니다.

| | 기본 버전 (`student`) | 학습 버전 (`student_full`) |
|---|---|---|
| 모델이 출력하는 것 | 메인 길, 전투·위험 구역, 갈림길 **개수** | 메인 길, 전투·위험 구역, 갈림길 **좌표**까지 전부 |
| 갈림길 좌표 | 추론할 때 코드가 생성 | 모델이 직접 출력 (코드 불필요) |
| 학습 정답 | 교사 응답 | 교사 응답 + 코드가 붙인 갈림길 (구역의 길 위/옆 배치 포함) |
| 규칙이 쓰이는 곳 | 데이터 생성 단계 + 추론 단계 | **데이터 생성 단계에서만** |

학습 버전은 "교사 + 규칙"이 함께 만든 결과를 학생이 통째로 배우는 방식이라, 학생은 규칙 없이 혼자 동작합니다.
대신 출력이 길고 좌표 조건이 까다로워서 기본 버전보다 어렵습니다. 얼마나 잘 되는지는 비교표의 학습 버전 항목으로 확인합니다.

H100(80GB) 한 장이면 두 버전을 모두 순서대로 돌릴 수 있습니다. 동시에 올라가는 모델은 항상 하나입니다.

## 1. 준비

이 폴더를 통째로 새 서버에 복사합니다. 서버는 인터넷이 되어야 합니다(패키지와 모델을 받습니다).

```bash
scp -r kd_pipeline 사용자@서버:/작업/경로/
```

GPU 메모리에 따라 `config.sh`의 값을 맞춥니다. 아래는 어림값이라 실제로는 조금 다를 수 있습니다.

| GPU 메모리 | 권장 설정 |
|---|---|
| 80GB (H100, A100 80GB) | 기본값 그대로 |
| 48GB (A6000, L40S) | `BATCH_SIZE=1`, `GRAD_ACCUM=16` |
| 24GB (RTX 3090, 4090) | `TEACHER_MODEL=Qwen/Qwen3-8B`, `TEACHER_4BIT=1`, `BATCH_SIZE=1`, `GRAD_ACCUM=16`, 비교 기준은 생략(`baseline` 단계 제외) |

공용 서버라면 `GPU_ID`를 비어 있는 GPU 번호로 바꾸고, 모델을 큰 디스크에 저장하려면 `HF_HOME`을 지정하세요.

## 2. 실행

```bash
cd kd_pipeline
bash 00_setup_env.sh        # 환경 구성 + 모델 받기 (한 번만)
tmux new -s kd              # 오래 걸리므로 tmux 안에서 실행 권장
bash run_all.sh             # 전 단계 실행
```

특정 단계만 다시 돌릴 수도 있습니다.

```bash
bash run_all.sh student compare      # 학생 학습과 비교표만 다시
GPU_ID=3 N_POOL=4000 bash run_all.sh # 설정을 한 번만 바꿔 실행
```

| 단계 | 하는 일 | 결과물 |
|---|---|---|
| `inputs` | 속성을 뽑고 교사 원본 모델로 플레이어 발화를 작성. 튜닝 전 교사 평가 | `data/seed.jsonl`, `data/seed_full.jsonl`, `data/pool.jsonl`, `data/eval.jsonl`, `results/teacher_base.json` |
| `teacher` | 소량 쌍 데이터(seed)로 교사 LoRA 튜닝 | `runs/teacher/` |
| `distill` | 튜닝한 교사 평가. pool 입력으로 대량 생성 후 규칙·의도·갈림길 배치 검사를 통과한 것만 채택. 두 버전의 학습 데이터를 함께 저장하고, 거절된 출력과 선호 쌍도 남김 | `data/distill.jsonl`, `data/distill_full.jsonl`, `data/distill_stats.json`, `data/distill_rejected.jsonl`, `data/dpo_pairs.jsonl`, `results/teacher_tuned.json` |
| `student` | 기본 버전 학생 학습 | `runs/student/` |
| `student_full` | 학습 버전 학생 학습 | `runs/student_full/` |
| `eval_students` | 두 학생을 한 서버에 올려 학습 전후 평가 | `results/student_base.json`, `student_distilled.json`, `student_base_full.json`, `student_full.json` |
| `baseline` | 지금 쓰는 모델(학습 없음)을 두 버전으로 평가 | `results/baseline_current.json`, `baseline_current_full.json` |
| `compare` | 모델별 비교표 (사람이 쓴 입력의 결과는 따로) | `results/summary.md`, `results/summary_human.md` |
| `merge` | 학생 어댑터를 합쳐 배포용 모델로 저장 | `runs/student_merged/`, `runs/student_full_merged/` |
| `review` | 학습 데이터와 모델 출력을 그림으로, 실패 분석을 보고서로 모음 (GPU 불필요) | `review/gallery.html`, `review/outputs.html`, `review/report.txt`, `review.zip` |
| `eval_fp8` | (선택, 기본 실행에 없음) 합친 기본 버전 학생을 FP8로 올려 같은 평가. merge 뒤에 `bash run_all.sh eval_fp8 compare` | `results/student_fp8.json` |

한 버전만 하려면 해당 단계만 빼고 실행합니다.

```bash
bash run_all.sh inputs teacher distill student eval_students baseline compare merge        # 기본 버전만
bash run_all.sh inputs teacher distill student_full eval_students baseline compare merge   # 학습 버전만
```

## 3. 결과에서 확인할 것

순서대로 확인하고, 앞 단계가 기대에 못 미치면 뒤 단계로 가기 전에 원인을 먼저 봅니다.

1. **입력 데이터**: `data/pool.jsonl`을 몇 줄 열어 발화가 자연스러운지, 속성과 맞는지 직접 읽어 봅니다.
2. **교사가 실제로 나아졌는지**: `teacher_tuned`가 `teacher_base`와 `baseline_current`보다 의도 반영률이 높아야 합니다. 차이가 없으면 seed 수(`N_SEED`)를 늘리거나 데이터를 점검합니다.
3. **채택률**: `data/distill_stats.json`의 `accept_rate`와 `reject_reasons`를 봅니다. 특정 속성에서 계속 떨어지면 교사가 그 표현을 못 배운 것입니다.
4. **기본 버전 학생**: `student_distilled`가 `student_base`보다 얼마나 올랐는지, `baseline_current`와 비교해 품질과 응답 시간이 어떤지 봅니다.
5. **학습 버전 학생**: `student_full`이 `student_base_full`, `baseline_current_full`보다 갈림길 규칙을 얼마나 더 잘 지키는지 봅니다. `data/distill_stats.json`의 `full_with_branch`(갈림길이 있는 정답 수)가 너무 적으면 `N_POOL`을 키웁니다.

비교표의 지표는 다음과 같습니다.

- 규칙 준수율: 보정 전 원본 출력이 필수 규칙을 모두 지킨 비율
- 전투 수 일치율: 요청한 전투 수와 출력의 전투 수가 같은 비율
- 의도 반영률: 언급된 속성(테마, 밀도, 길 모양·너비, 전투 크기·배치)을 반영한 비율. 길 모양은 굴곡도(길 길이 ÷ 직선거리)와 방향 전환 횟수로 판정
- 보정 후 통과율: 자동 보정을 거친 뒤 규칙과 의도를 모두 만족한 비율
- 갈림길 규칙 준수율 (학습 버전): 모델이 직접 만든 갈림길이 규칙(꺾이는 지점에서 시작, 다른 길·구역과 겹치지 않음)을 지킨 비율

기본 버전의 규칙 준수율은 메인 길과 구역(전투·위험 구역)만 본 값이고, 학습 버전은 갈림길까지 포함한 값이라 두 숫자를 그대로 비교하면 안 됩니다. 같은 버전끼리(학습 전과 후) 비교하세요.
- 응답 시간: 요청을 하나씩 보냈을 때의 시간. 학습 서버 기준이므로 12GB PC에서는 따로 재야 합니다

### 보정 없이 쓰는 모델을 목표로 한다면

비교표의 **규칙 준수율 (보정 전)**이 "보정을 뺐을 때 그대로 쓸 수 있는 비율"입니다. 이 값을 높이는 게 목표라면
`DISTILL_CLEAN_ONLY=1 bash run_all.sh distill student`로 실행해, 보정 없이 통과한 교사 응답만 학습에 쓰세요.
Gradio 앱에서는 "자동 보정 사용"을 끄면 모델의 원본 출력을 그대로 볼 수 있고, 규칙 위반 시 다시 생성하는 횟수도 정할 수 있습니다.

## 4. 12GB PC에 올리기

쓸 버전의 폴더를 12GB PC로 복사한 뒤 띄웁니다.

`VLLM_USE_FLASHINFER_SAMPLER=0`은 FlashInfer 샘플러를 끄는 설정이다. 이 샘플러는 처음 쓸 때 `ninja`와 `nvcc`로 커널을 컴파일하는데, 둘이 없는 환경에서는 vLLM이 시작하다 죽는다. CUDA 툴킷이 있는 PC라면 빼도 된다.

```bash
# 기본 버전: 갈림길 좌표는 앱의 코드가 생성
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve runs/student_merged --served-model-name pcg-student --max-model-len 4096 --gpu-memory-utilization 0.85
python app.py

# 학습 버전: 모델이 전부 출력. 앱과 API가 학습 버전 형식으로 요청하도록 환경변수를 준다
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve runs/student_full_merged --served-model-name pcg-student-full --max-model-len 6144 --gpu-memory-utilization 0.85
PCG_GEN_MODE=model python app.py
```

앱 화면의 "갈림길 좌표를 만드는 주체"에서도 바꿀 수 있습니다. 학습 버전 모델에는 "모델이 생성", 그 밖의 모델에는 "코드가 생성"을 고르세요.
학습 버전에서 "자동 보정 사용"을 켜 두면, 모델이 만든 갈림길이 규칙에 맞을 때는 그대로 쓰고 틀렸을 때만 코드가 다시 만듭니다. 끄면 모델 출력 그대로입니다.

응답 시간을 같은 PC에서 비교하려면 `04_eval.py`를 그 PC에서 한 번 더 실행합니다.

```bash
python 04_eval.py --model pcg-student --tag student_on_12gb
python 04_eval.py --model pcg-student-full --tag student_full_on_12gb --full
```

## 5. 파일 구성

| 파일 | 설명 |
|---|---|
| `config.sh` | 설정 (경로, GPU, 모델, 데이터 규모, 학습) |
| `00_setup_env.sh` | 가상환경 두 개(serve, train)와 모델 준비 |
| `run_all.sh`, `lib.sh` | 전체 실행, vLLM 켜고 끄기 |
| `pcg_core.py` | 스키마, 시스템 프롬프트, 필수 규칙 검증과 자동 보정, 갈림길 생성 (app.py와 같은 로직) |
| `sync_core.py` | app.py의 규칙을 바꿨을 때 `python sync_core.py app.py`로 pcg_core.py를 다시 만듦 |
| `attributes.py` | 속성 샘플링, 속성에 맞는 레이아웃 생성, 의도 반영 판정, 수정 요청 예시 생성 |
| `01_make_inputs.py` | 발화 작성과 검증, seed/pool/eval 구성 |
| `02_train_lora.py` | LoRA 학습 (교사·학생 공용, 응답 부분에만 loss) |
| `03_teacher_generate.py` | 교사 생성과 필터링, 증류 데이터 구성 |
| `04_eval.py`, `05_compare.py` | 평가와 비교표 |
| `06_merge_lora.py` | 어댑터 병합 |
| `07_review.py` | 결과 모음: 학습 데이터·모델 출력 그림과 실패 분석 보고서 (외부 패키지 불필요) |
| `api.py`, `unreal_contract.py` | 언리얼·백엔드용 LLM 서버와, 언리얼 파서 조건에 맞춘 응답 검사·정리 |
| `tests/check_unreal_api.py`, `examples/backend_relay.py` | 연동 점검 스크립트, 백엔드 중계 예시 |
| `examples/eval_human.example.jsonl` | 사람이 쓴 평가 입력 형식 예시 (`data/eval_human.jsonl`로 복사해 채운다) |
| `app.py` | Gradio 테스트 앱 |
| `convert_format.py` | Zone JSON 형식 변환기 (v1 ↔ v2), 다른 패키지 불필요 |
| `tests/mock_vllm.py` | GPU 없이 흐름만 확인하는 가짜 서버 |

## 6. 문제가 생기면

- **vLLM이 안 뜸**: `logs/vllm.log`의 마지막 부분을 봅니다. 메모리 부족이면 `GPU_UTIL`을 낮추거나, 다른 프로세스가 GPU를 쓰고 있는지 `nvidia-smi`로 확인합니다.
- **학습 중 메모리 부족**: `BATCH_SIZE=1 GRAD_ACCUM=16`으로 줄이고, 교사라면 `TEACHER_4BIT=1`을 켭니다.
- **채택률이 너무 낮음**: `03_teacher_generate.py`의 `--n_samples`를 늘리거나 `N_POOL`을 키웁니다.
- **발화 확보 수가 목표보다 적음**: 검증에서 많이 탈락한 것입니다. `N_POOL`을 키우거나, 발화 품질을 확인한 뒤 `01_make_inputs.py --no_verify`로 검증을 끌 수 있습니다.

## 7. 알아둘 점

- 구역은 spawn, combat, danger(위험 구역), goal 네 종류입니다. 위험 구역은 갈림길과 무관한 독립된 구역으로, 말이 없으면 1개가 기본입니다. 전투처럼 메인 길 위나 가까이에 놓이고, 전투·위험 구역은 서로 겹치지 않으며 spawn·goal과도 겹치지 않습니다.
- 갈림길은 메인 길에 다시 합류하는 길(`shortcut`)과 막다른 길(`branch`) 두 종류이고, 전투·위험 구역과 무관하게 길 모양만 보고 만듭니다. 기본 버전에서는 모델이 개수만 정하고 코드가 좌표를 만들며, 학습 버전에서는 모델이 좌표까지 출력합니다.
- 내보내는 JSON 형식은 v1(기존 이름)과 v2(일반화된 이름) 두 가지입니다. v2는 밀도 이름을 `large_prop_density` / `obstacle_density` / `ground_cover_density`로 쓰고, 갈림길을 실제 길이에 따라 `shortcut` / `detour` / `dead_end`로 나눕니다. 모델의 학습과 평가는 항상 v1 기준이고, 앱("결과 JSON 형식")과 API(`format_version`)가 내보낼 때만 바꿉니다. 파일 변환은 `python convert_format.py layout.json --to 2`.
- 최종 JSON의 모양은 두 버전이 같습니다. 모델이 내는 개수 필드(`combat_count`, `danger_count`, `branch_count`)는 앱과 API가 빼고 돌려줍니다.
- 학습 버전의 정답에는 구역을 길 위나 옆에 두는 무작위 배치도 미리 반영되어 있어, 학습 버전 모델에는 코드의 구역 배치를 적용하지 않습니다.
- 속성 판정은 범위와 임계값으로 정한 근사 기준입니다. 기준은 `attributes.py` 위쪽 상수에서 조정합니다.
- 수정 요청 예시는 정해진 문장 틀에서 만들기 때문에 표현이 다양하지 않습니다.
- 이 묶음은 응답을 학습하는 시퀀스 수준 증류까지 포함합니다. 같은 Qwen3 계열 간 확률 분포 증류는 다음 단계 확장입니다.
- `pcg_core.py`는 `app.py`의 규칙을 복사한 것이라, 앱의 규칙을 바꾸면 `python sync_core.py app.py`로 다시 만들어야 합니다.
