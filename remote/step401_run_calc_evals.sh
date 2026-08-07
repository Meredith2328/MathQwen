#!/bin/bash
# Serial calc-task evals: base, grpo ckpt30, grpo ckpt60
set -e
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
DATA=/mnt/data/projects/chap11/agent_math/data/test.jsonl
OUT=/mnt/data/projects/chap11/results/agent_math
mkdir -p logs

echo "=== base ==="
$PY $EV --task calc --data $DATA --n 100 --max-new 320 --max-rounds 3 --batch 16 \
  --out $OUT/base_eval_v2.json 2>&1 | grep -E "FINAL|round" | tail -5

echo "=== grpo ckpt30 ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_math_grpo/checkpoint-30 \
  --data $DATA --n 100 --max-new 320 --max-rounds 3 --batch 16 --out $OUT/grpo30_eval_v2.json 2>&1 \
  | grep -E "FINAL|round" | tail -5

echo "=== grpo ckpt60 ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_math_grpo \
  --data $DATA --n 100 --max-new 320 --max-rounds 3 --batch 16 --out $OUT/grpo_eval_v2.json 2>&1 \
  | grep -E "FINAL|round" | tail -5

echo ALL_DONE
