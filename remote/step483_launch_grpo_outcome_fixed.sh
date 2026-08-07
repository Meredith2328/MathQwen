#!/bin/bash
# GRPO (fixed, outcome-only reward, conservative) on Hard.
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_ENTITY=10pi-fudan-university-school-of-management
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29550 \
  /mnt/data/scripts/step405_grpo_multistep.py \
  --init-adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_hard \
  --data /mnt/data/projects/chap11/agent_math/data/train_hard.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard_fixed_outcome \
  --exp agent_grpo_hard_fixed_outcome --max-steps 30 --reward-mode outcome \
  --num-gen 16 --temperature 1.0 --beta 0.05 --max-completion 1536 --wandb \
  > /mnt/data/projects/chap11/logs/grpo_hard_fixed_outcome.log 2>&1 < /dev/null & echo $! > /tmp/grpo_hard_fixed_outcome_pid'
sleep 5
echo "pid: $(cat /tmp/grpo_hard_fixed_outcome_pid 2>/dev/null)"
