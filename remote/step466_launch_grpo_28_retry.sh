#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29523 \
  /mnt/data/scripts/step405_grpo_multistep.py \
  --init-adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_28 \
  --data /mnt/data/projects/chap11/agent_math/data/train_28.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_grpo_28 \
  --exp agent_grpo_28 --max-steps 60 --reward-mode process \
  --num-gen 8 --temperature 1.2 --beta 0.01 --max-completion 3072 \
  --max-tool-iterations 40 --per-device-batch 2 --wandb \
  > /mnt/data/projects/chap11/logs/grpo_28.log 2>&1 < /dev/null & echo $! > /tmp/grpo_28_pid'
sleep 5
echo "pid: $(cat /tmp/grpo_28_pid 2>/dev/null)"
