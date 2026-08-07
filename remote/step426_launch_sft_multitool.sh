#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step422_sft_multitool.py \
  --epochs 4 --lr 1e-4 --exp agent_sft_multitool --wandb \
  > /mnt/data/projects/chap11/logs/sft_multitool.log 2>&1 < /dev/null & echo $! > /tmp/sft_multitool_pid'
sleep 5
echo "pid: $(cat /tmp/sft_multitool_pid 2>/dev/null)"
