#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step422_sft_multitool.py \
  --data /mnt/data/projects/chap11/agent_math/data/train_planning.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_sft_planning \
  --epochs 4 --lr 1e-4 --max-length 2560 --exp agent_sft_planning --wandb \
  > /mnt/data/projects/chap11/logs/sft_planning.log 2>&1 < /dev/null & echo $! > /tmp/sft_plan_pid'
sleep 5
echo "pid: $(cat /tmp/sft_plan_pid 2>/dev/null)"
