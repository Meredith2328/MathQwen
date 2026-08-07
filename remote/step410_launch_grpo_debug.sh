#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
export TRL_DEBUG_COMPLETIONS=1
cd /mnt/data/projects/chap11
setsid bash -c 'nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29511 \
  /mnt/data/scripts/step405_grpo_multistep.py \
  --init-adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_multistep \
  --max-steps 8 --exp agent_grpo_debug \
  > /mnt/data/projects/chap11/logs/grpo_debug.log 2>&1 < /dev/null & echo $! > /tmp/grpo_debug_pid'
sleep 5
echo "pid: $(cat /tmp/grpo_debug_pid 2>/dev/null)"
