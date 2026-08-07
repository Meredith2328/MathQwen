#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
mkdir -p /mnt/data/projects/chap11/agent/models
cd /mnt/data/projects/chap11/agent
setsid bash -c 'nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step244_agent_grpo.py \
  --max-steps 80 --n-train 400 --exp agent_grpo_full --wandb \
  > /mnt/data/logs_agent_train.log 2>&1 < /dev/null & echo $! > /tmp/agent_train_pid'
sleep 5
echo "train pid: $(cat /tmp/agent_train_pid 2>/dev/null)"
