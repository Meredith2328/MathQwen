#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29518 \
  /mnt/data/scripts/step405_grpo_multistep.py \
  --init-adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_longchain \
  --data /mnt/data/projects/chap11/agent_math/data/train_longchain.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_grpo_longchain \
  --exp agent_grpo_longchain --max-steps 60 --reward-mode process \
  --num-gen 16 --temperature 1.2 --beta 0.01 --max-completion 2048 --wandb \
  > /mnt/data/projects/chap11/logs/grpo_longchain.log 2>&1 < /dev/null & echo $! > /tmp/grpo_lc_pid'
sleep 5
echo "pid: $(cat /tmp/grpo_lc_pid 2>/dev/null)"
