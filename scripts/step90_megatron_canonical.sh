#!/bin/bash
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/megatron
export EVAL_PY=/mnt/data/envs/megatron/bin/python

bash /mnt/data/scripts/run_exp.sh megatron canonical all \
  "EXP_NAME=canonical EXIT_INTERVAL=24 PROMPTS_PER_STEP=64 G=8 KL_BETA=0.001 LR=1e-6 MAX_SEQ=2048 INF_MAX_REQS=64 BUFFER_GB=4 bash /mnt/data/projects/chap11/megatron/run_qwen3_0_6b_grpo.sh" \
  "" "" "megatron native GRPO canonical 2gpu"
echo "=== megatron canonical done $(date) ==="
