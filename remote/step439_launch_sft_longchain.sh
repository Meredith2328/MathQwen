#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step404_sft_multistep.py \
  --multi /mnt/data/projects/chap11/agent_math/data/train_longchain.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_sft_longchain \
  --epochs 3 --lr 1e-4 --max-length 3072 --exp agent_sft_longchain --wandb \
  > /mnt/data/projects/chap11/logs/sft_longchain.log 2>&1 < /dev/null & echo $! > /tmp/sft_lc_pid'
sleep 5
echo "pid: $(cat /tmp/sft_lc_pid 2>/dev/null)"
