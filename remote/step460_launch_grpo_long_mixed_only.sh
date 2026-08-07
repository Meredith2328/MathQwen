#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29521 \
  /mnt/data/scripts/step405_grpo_multistep.py \
  --init-adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_long_mixed \
  --data /mnt/data/projects/chap11/agent_math/data/train_long_mixed.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_grpo_long_mixed \
  --exp agent_grpo_long_mixed --max-steps 80 --reward-mode process \
  --num-gen 16 --temperature 1.2 --beta 0.01 --max-completion 4096 \
  --max-tool-iterations 32 --wandb \
  > /mnt/data/projects/chap11/logs/grpo_long_mixed.log 2>&1 < /dev/null & echo $! > /tmp/grpo_lm_pid'
sleep 5
echo "pid: $(cat /tmp/grpo_lm_pid 2>/dev/null)"
