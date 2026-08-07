#!/bin/bash
# Ablation runs (serial, one at a time):
#   1) grpo_hard_outcome: SFT_hard init + outcome-only reward (60 steps)
#   2) grpo_hard_cold:    base init (cold start) + process reward (100 steps)
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
cd /mnt/data/projects/chap11
mkdir -p logs
DATA=/mnt/data/projects/chap11/agent_math/data/train_hard.jsonl
SFT=/mnt/data/projects/chap11/agent_math/models/agent_sft_hard

setsid bash -c "nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29514 \
  /mnt/data/scripts/step405_grpo_multistep.py --init-adapter ${SFT} --data ${DATA} \
  --out /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard_outcome \
  --exp agent_grpo_hard_outcome --max-steps 60 --reward-mode outcome \
  --num-gen 16 --temperature 1.2 --beta 0.01 --max-completion 1536 --wandb \
  > /mnt/data/projects/chap11/logs/grpo_hard_outcome.log 2>&1 < /dev/null &"
for i in $(seq 1 240); do
  grep -q AGENT_GRPO_MULTISTEP_OK /mnt/data/projects/chap11/logs/grpo_hard_outcome.log 2>/dev/null && break
  sleep 10
done
echo "ABLATION1_DONE"

setsid bash -c "nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29515 \
  /mnt/data/scripts/step405_grpo_multistep.py --init-adapter __none__ --data ${DATA} \
  --out /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard_cold \
  --exp agent_grpo_hard_cold --max-steps 100 --reward-mode process \
  --num-gen 16 --temperature 1.2 --beta 0.01 --max-completion 1536 --wandb \
  > /mnt/data/projects/chap11/logs/grpo_hard_cold.log 2>&1 < /dev/null &"
for i in $(seq 1 300); do
  grep -q AGENT_GRPO_MULTISTEP_OK /mnt/data/projects/chap11/logs/grpo_hard_cold.log 2>/dev/null && break
  sleep 10
done
echo "ABLATION2_DONE"
