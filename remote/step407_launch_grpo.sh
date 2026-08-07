#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
mkdir -p /mnt/data/projects/chap11/logs
cd /mnt/data/projects/chap11
setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 \
  /mnt/data/scripts/step405_grpo_multistep.py \
  --init-adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_multistep \
  --max-steps 100 --exp agent_grpo_multistep --wandb \
  > /mnt/data/projects/chap11/logs/grpo_multistep.log 2>&1 < /dev/null & echo $! > /tmp/grpo_multistep_pid'
sleep 5
echo "pid: $(cat /tmp/grpo_multistep_pid 2>/dev/null)"
