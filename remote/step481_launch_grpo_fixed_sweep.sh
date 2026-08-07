#!/bin/bash
# GRPO (fixed) sweep on Hard: beta=0.05 x {20, 60} steps, temp 1.2.
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_ENTITY=10pi-fudan-university-school-of-management
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/data/projects/chap11
mkdir -p logs

setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29548 \
  /mnt/data/scripts/step405_grpo_multistep.py \
  --init-adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_hard \
  --data /mnt/data/projects/chap11/agent_math/data/train_hard.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard_fixed_b05_20 \
  --exp agent_grpo_hard_fixed_b05_20 --max-steps 20 --reward-mode process \
  --num-gen 16 --temperature 1.2 --beta 0.05 --max-completion 1536 --wandb \
  > /mnt/data/projects/chap11/logs/grpo_hard_b05_20.log 2>&1 < /dev/null & echo $! > /tmp/grpo_hard_b05_20_pid'

for i in $(seq 1 90); do
  grep -q AGENT_GRPO_MULTISTEP_OK /mnt/data/projects/chap11/logs/grpo_hard_b05_20.log 2>/dev/null && break
  sleep 10
done
echo B05_20_DONE

setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29549 \
  /mnt/data/scripts/step405_grpo_multistep.py \
  --init-adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_hard \
  --data /mnt/data/projects/chap11/agent_math/data/train_hard.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard_fixed_b05_60 \
  --exp agent_grpo_hard_fixed_b05_60 --max-steps 60 --reward-mode process \
  --num-gen 16 --temperature 1.2 --beta 0.05 --max-completion 1536 --wandb \
  > /mnt/data/projects/chap11/logs/grpo_hard_b05_60.log 2>&1 < /dev/null & echo $! > /tmp/grpo_hard_b05_60_pid'
for i in $(seq 1 90); do
  grep -q AGENT_GRPO_MULTISTEP_OK /mnt/data/projects/chap11/logs/grpo_hard_b05_60.log 2>/dev/null && break
  sleep 10
done
echo B05_60_DONE
