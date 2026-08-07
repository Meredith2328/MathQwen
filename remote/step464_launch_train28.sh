#!/bin/bash
# Train-28: SFT then GRPO (serial), chains 16-28, max_completion 4096, tool iterations 40.
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
cd /mnt/data/projects/chap11
mkdir -p logs

setsid bash -c 'nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step404_sft_multistep.py \
  --multi /mnt/data/projects/chap11/agent_math/data/train_28.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_sft_28 \
  --epochs 3 --lr 1e-4 --max-length 4608 --batch 2 --grad-accum 4 \
  --exp agent_sft_28 --wandb \
  > /mnt/data/projects/chap11/logs/sft_28.log 2>&1 < /dev/null & echo $! > /tmp/sft_28_pid'

for i in $(seq 1 300); do
  grep -q AGENT_SFT_MULTISTEP_OK /mnt/data/projects/chap11/logs/sft_28.log 2>/dev/null && break
  sleep 10
done
echo SFT_28_DONE

setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29522 \
  /mnt/data/scripts/step405_grpo_multistep.py \
  --init-adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_28 \
  --data /mnt/data/projects/chap11/agent_math/data/train_28.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_grpo_28 \
  --exp agent_grpo_28 --max-steps 60 --reward-mode process \
  --num-gen 16 --temperature 1.2 --beta 0.01 --max-completion 4096 \
  --max-tool-iterations 40 --wandb \
  > /mnt/data/projects/chap11/logs/grpo_28.log 2>&1 < /dev/null & echo $! > /tmp/grpo_28_pid'

for i in $(seq 1 500); do
  grep -q AGENT_GRPO_MULTISTEP_OK /mnt/data/projects/chap11/logs/grpo_28.log 2>/dev/null && break
  sleep 10
done
echo GRPO_28_DONE
