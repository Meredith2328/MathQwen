#!/bin/bash
grep -n '^import re' /mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py | head -2
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export TRL_TOOL_DEBUG=1
cd /mnt/data/projects/chap11/agent_math
timeout 900 /mnt/data/envs/ds/bin/python /mnt/data/scripts/step344_math_agent_grpo.py --max-steps 6 --n-train 64 --exp agent_math_grpo_smoke --wandb 2>&1 | tail -25
