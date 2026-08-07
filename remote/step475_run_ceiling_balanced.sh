#!/bin/bash
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
OUT=/mnt/data/projects/chap11/results/agent_math
CEIL=/mnt/data/projects/chap11/agent_math/data/test_ceiling.jsonl
mkdir -p logs

echo "=== ceiling full: sft_balanced ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_balanced \
  --data $CEIL --n 210 --max-new 512 --max-rounds 34 --batch 8 \
  --out $OUT/eval_ceil_sft_balanced.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== ceiling full: grpo_balanced ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_balanced \
  --data $CEIL --n 210 --max-new 512 --max-rounds 34 --batch 8 \
  --out $OUT/eval_ceil_grpo_balanced.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo CEILING_BALANCED_DONE
