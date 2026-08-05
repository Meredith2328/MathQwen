#!/bin/bash
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/original
BASE=/mnt/data/models/Qwen3-0.6B
EVAL=/mnt/data/projects/chap11/common/gsm8k_eval.py
PY=/mnt/data/envs/ha/bin/python
RES=/mnt/data/projects/chap11/results/original
mkdir -p $RES

run_eval() {
  local name=$1; local model=$2; local adapter=${3:-}
  local args="--model $model --n 500 --max-new-tokens 512 --out $RES/${name}_eval.json"
  if [ -n "$adapter" ]; then args="$args --adapter $adapter"; fi
  echo "=== eval $name $(date) ==="
  $PY $EVAL $args 2>&1 | tail -4
}

run_eval baseline "$BASE"
run_eval quick_sft "$BASE" /mnt/data/projects/chap11/original/output/quick_test/sft
run_eval quick_grpo "$BASE" /mnt/data/projects/chap11/original/output/quick_test/grpo
run_eval pipeline_sft "$BASE" /mnt/data/projects/chap11/original/output/pipeline/sft_model
run_eval pipeline_grpo "$BASE" /mnt/data/projects/chap11/original/output/pipeline/grpo_model
echo "=== all evals done $(date) ==="
