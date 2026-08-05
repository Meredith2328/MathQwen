#!/bin/bash
# Experiment 2 smoke: confirm agentic GRPO (function calling) starts training, then stop.
set -u
export WANDB_API_KEY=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
cd /mnt/data/scripts
setsid bash -c 'nohup bash -c "cd /mnt/data/projects/chap11/agent && /mnt/data/envs/ds/bin/python /mnt/data/scripts/step244_agent_grpo.py --max-steps 6 --n-train 160 --exp agent_grpo_smoke --wandb" > /mnt/data/logs/agent_smoke.log 2>&1 < /dev/null & echo $! > /tmp/agent_pid'
sleep 8
echo "pid: $(cat /tmp/agent_pid 2>/dev/null)"
