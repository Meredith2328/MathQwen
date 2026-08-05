#!/bin/bash
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/megatron
export EVAL_PY=/mnt/data/envs/megatron/bin/python
export EVAL_N=100
EXP=meg2_smoke

bash /mnt/data/scripts/run_exp.sh megatron "$EXP" all \
  "EXP_NAME=$EXP EXIT_INTERVAL=8 SAVE_INTERVAL=8 PROMPTS_PER_STEP=64 G=8 KL_BETA=0.001 LR=1e-6 MAX_SEQ=1024 INF_MAX_REQS=64 BUFFER_GB=4 bash /mnt/data/projects/chap11/megatron/run_qwen3_0_6b_grpo.sh" \
  "" "" "megatron unified-reward smoke"
bash /mnt/data/scripts/step91_megatron_eval.sh "$EXP"
echo "=== meg2_smoke done $(date) ==="
