#!/usr/bin/env bash
set -eo pipefail
export HOME=/root
export VLLM_USE_FLASHINFER_SAMPLER=0
nvidia-smi
apt-get update && apt-get install -y curl || true
cd /root/kd_pipeline
bash run_all.sh 2>&1 | tee logs/job_$(date +%m%d_%H%M).log
