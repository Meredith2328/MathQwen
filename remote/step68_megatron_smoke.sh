#!/bin/bash
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/megatron
export EVAL_PY=/mnt/data/envs/megatron/bin/python

bash /mnt/data/scripts/run_exp.sh megatron smoke all \
  "EXP_NAME=smoke EXIT_INTERVAL=2 PROMPTS_PER_STEP=16 G=4 MAX_SEQ=1024 INF_MAX_REQS=32 bash /mnt/data/projects/chap11/megatron/run_qwen3_0_6b_grpo.sh" \
  "" "" "megatron native GRPO smoke: 2 steps local/unfused 2gpu"
