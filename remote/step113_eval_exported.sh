#!/bin/bash
# Eval an exported HF dir with the unified GSM8K eval.
set -e
source /mnt/data/scripts/env.sh
export HF_HUB_OFFLINE=1
MODEL=${1:-/mnt/data/projects/chap11/verl/hf_export/qwen3_0_6b_grpo_canonical}
OUT=${2:-/mnt/data/projects/chap11/results/verl/canonical_eval.json}
EVAL_PY=${EVAL_PY:-/mnt/data/envs/verl/bin/python}
N=${EVAL_N:-500}
$EVAL_PY /mnt/data/projects/chap11/common/gsm8k_eval.py \
  --model "$MODEL" --n "$N" --max-new-tokens 512 --out "$OUT"
echo "=== eval done $(date) ==="
