#!/bin/bash
# Usage: bash step38_eval_one.sh <name> <model_dir> [out_tag]
source /mnt/data/scripts/env.sh
NAME=$1; MODEL=$2
PY=/mnt/data/envs/ha/bin/python
EVAL=/mnt/data/projects/chap11/common/gsm8k_eval.py
RES=/mnt/data/projects/chap11/results/original
mkdir -p $RES
echo "=== eval $NAME $(date) ==="
$PY $EVAL --model "$MODEL" --n 500 --max-new-tokens 512 --out $RES/${NAME}_eval.json
echo "=== done $NAME $(date) ==="
