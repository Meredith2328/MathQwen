#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29517 \
  /mnt/data/scripts/step423_grpo_multitool.py \
  --init-adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_multitool \
  --max-steps 60 --exp agent_grpo_multitool --wandb \
  > /mnt/data/projects/chap11/logs/grpo_multitool.log 2>&1 < /dev/null & echo $! > /tmp/grpo_mt_pid'
sleep 5
echo "pid: $(cat /tmp/grpo_mt_pid 2>/dev/null)"
