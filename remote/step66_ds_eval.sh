#!/bin/bash
source /mnt/data/scripts/env.sh
PY=/mnt/data/envs/ds/bin/python
EVAL=/mnt/data/projects/chap11/common/gsm8k_eval.py
RES=/mnt/data/projects/chap11/results/deepspeed
BASE=/mnt/data/models/Qwen3-0.6B
ADAPTER=/mnt/data/projects/chap11/deepspeed/models/baseline_zero2
echo "=== eval ds baseline $(date) ==="
$PY $EVAL --model "$BASE" --adapter "$ADAPTER" --n 500 --max-new-tokens 512 --out $RES/baseline_zero2_eval.json
echo "=== done $(date) ==="
