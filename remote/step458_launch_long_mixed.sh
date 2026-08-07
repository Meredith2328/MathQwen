#!/bin/bash
# Train long-tail mixed model: SFT then GRPO (serial).
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
cd /mnt/data/projects/chap11
mkdir -p logs

setsid bash -c 'nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step404_sft_multistep.py \
  --multi /mnt/data/projects/chap11/agent_math/data/train_long_mixed.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_sft_long_mixed \
  --epochs 3 --lr 1e-4 --max-length 4096 --exp agent_sft_long_mixed --wandb \
  > /mnt/data/projects/chap11/logs/sft_long_mixed.log 2>&1 < /dev/null & echo $! > /tmp/sft_lm_pid'

for i in $(seq 1 300); do
  grep -q AGENT_SFT_MULTISTEP_OK /mnt/data/projects/chap11/logs/sft_long_mixed.log 2>/dev/null && break
  sleep 10
done
echo SFT_LONG_MIXED_DONE

setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29521 \
  /mnt/data/scripts/step405_grpo_multistep.py \
  --init-adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_long_mixed \
  --data /mnt/data/projects/chap11/agent_math/data/train_long_mixed.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_grpo_long_mixed \
  --exp agent_grpo_long_mixed --max-steps 80 --reward-mode process \
  --num-gen 16 --temperature 1.2 --beta 0.01 --max-completion 4096 \
  --max-tool-iterations 32 --wandb \
  > /mnt/data/projects/chap11/logs/grpo_long_mixed.log 2>&1 < /dev/null & echo $! > /tmp/grpo_lm_pid'

for i in $(seq 1 400); do
  grep -q AGENT_GRPO_MULTISTEP_OK /mnt/data/projects/chap11/logs/grpo_long_mixed.log 2>/dev/null && break
  sleep 10
done
echo GRPO_LONG_MIXED_DONE
