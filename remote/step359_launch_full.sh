#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
cd /mnt/data/projects/chap11/agent_math
setsid bash -c 'nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step344_math_agent_grpo.py \
  --max-steps 60 --n-train 300 --exp agent_math_grpo_full --wandb \
  > /mnt/data/logs_agent_math_train.log 2>&1 < /dev/null & echo $! > /tmp/agent_math_pid'
sleep 5
echo "pid: $(cat /tmp/agent_math_pid 2>/dev/null)"
