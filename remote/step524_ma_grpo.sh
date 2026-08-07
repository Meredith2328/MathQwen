#!/bin/bash
# GRPO (process reward) on MultiApp-Agent, starting from the SFT adapter.
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_ENTITY=10pi-fudan-university-school-of-management
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/data/projects/chap11
LOG=/mnt/data/projects/chap11/logs/grpo_ma.log
setsid bash -c "nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29531 \
  /mnt/data/scripts/step503_ma_grpo.py \
  --model /mnt/data/models/Qwen3-0.6B \
  --init-adapter /mnt/data/projects/chap11/ma_bench/models/ma_sft \
  --data /mnt/data/projects/chap11/ma_bench/data/train.jsonl \
  --tools /mnt/data/projects/chap11/ma_bench/data/tools_train.json \
  --out /mnt/data/projects/chap11/ma_bench/models/ma_grpo \
  --n-train 234 --max-steps 90 --exp ma_grpo --num-gen 8 --temperature 1.1 \
  --beta 0.02 --max-completion 3072 --per-device-batch 2 --grad-accum 2 \
  --wandb \
  > $LOG 2>&1 < /dev/null & echo \$! > /tmp/ma_grpo_pid"
sleep 3
echo "grpo pid: $(cat /tmp/ma_grpo_pid)"
