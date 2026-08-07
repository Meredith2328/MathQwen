#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
mkdir -p /mnt/data/projects/chap11/logs
cd /mnt/data/projects/chap11
setsid bash -c 'nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step404_sft_multistep.py \
  --epochs 3 --lr 1e-4 --exp agent_sft_multistep --wandb \
  > /mnt/data/projects/chap11/logs/sft_multistep.log 2>&1 < /dev/null & echo $! > /tmp/sft_multistep_pid'
sleep 5
echo "pid: $(cat /tmp/sft_multistep_pid 2>/dev/null)"
