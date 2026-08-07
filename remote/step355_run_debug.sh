#!/bin/bash
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export TRL_TOOL_DEBUG=1
cd /mnt/data/projects/chap11/agent_math
timeout 900 /mnt/data/envs/ds/bin/python /mnt/data/scripts/step344_math_agent_grpo.py --max-steps 2 --n-train 32 --exp dbg 2>&1 | grep -E 'TRL_TOOL_DEBUG|call_frequency|reward_fn/mean|Error|Traceback' | head -12
