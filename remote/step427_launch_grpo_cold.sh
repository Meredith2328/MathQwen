#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29516 \
  /mnt/data/scripts/step405_grpo_multistep.py --init-adapter __none__ \
  --data /mnt/data/projects/chap11/agent_math/data/train_hard.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard_cold \
  --exp agent_grpo_hard_cold --max-steps 30 --reward-mode process \
  --num-gen 8 --temperature 1.2 --beta 0.01 --max-completion 768 --wandb \
  > /mnt/data/projects/chap11/logs/grpo_hard_cold.log 2>&1 < /dev/null & echo $! > /tmp/grpo_cold_pid'
sleep 5
echo "pid: $(cat /tmp/grpo_cold_pid 2>/dev/null)"
