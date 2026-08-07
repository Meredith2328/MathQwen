#!/bin/bash
# Re-run Hard GRPO with the TRL ref-adapter fix (merge init adapter, fresh LoRA).
# Output goes to a NEW dir so the buggy no-op adapter is preserved for audit.
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_ENTITY=10pi-fudan-university-school-of-management
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29547 \
  /mnt/data/scripts/step405_grpo_multistep.py \
  --init-adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_hard \
  --data /mnt/data/projects/chap11/agent_math/data/train_hard.jsonl \
  --out /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard_fixed \
  --exp agent_grpo_hard_fixed --max-steps 60 --reward-mode process \
  --num-gen 16 --temperature 1.2 --beta 0.01 --max-completion 1536 --wandb \
  > /mnt/data/projects/chap11/logs/grpo_hard_fixed.log 2>&1 < /dev/null & echo $! > /tmp/grpo_hard_fixed_pid'
sleep 5
echo "pid: $(cat /tmp/grpo_hard_fixed_pid 2>/dev/null)"
