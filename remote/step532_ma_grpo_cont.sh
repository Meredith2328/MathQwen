#!/bin/bash
# Continue GRPO from a saved checkpoint adapter.
set -u
ADAPTER=${1:-/mnt/data/projects/chap11/ma_bench/models/ma_grpo/checkpoint-30}
OUT=${2:-/mnt/data/projects/chap11/ma_bench/models/ma_grpo_cont}
MAX_STEPS=${3:-60}
PORT=${4:-29532}
TEMP=${5:-1.0}
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_ENTITY=10pi-fudan-university-school-of-management
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/data/projects/chap11
LOG=/mnt/data/projects/chap11/logs/grpo_ma_cont.log
setsid bash -c "nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port $PORT \
  /mnt/data/scripts/step503_ma_grpo.py \
  --model /mnt/data/models/Qwen3-0.6B \
  --init-adapter $ADAPTER \
  --data /mnt/data/projects/chap11/ma_bench/data/train.jsonl \
  --tools /mnt/data/projects/chap11/ma_bench/data/tools_train.json \
  --out $OUT \
  --n-train 234 --max-steps $MAX_STEPS --exp ma_grpo_cont --num-gen 8 --temperature $TEMP \
  --beta 0.02 --max-completion 3072 --per-device-batch 2 --grad-accum 2 \
  --wandb \
  > $LOG 2>&1 < /dev/null & echo \$! > /tmp/ma_grpo_cont_pid"
sleep 3
echo "grpo cont pid: $(cat /tmp/ma_grpo_cont_pid)"
