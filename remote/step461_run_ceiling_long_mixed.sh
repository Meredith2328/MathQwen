#!/bin/bash
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
OUT=/mnt/data/projects/chap11/results/agent_math
CEIL=/mnt/data/projects/chap11/agent_math/data/test_ceiling.jsonl
mkdir -p logs

echo "=== ceiling full: sft_long_mixed ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_long_mixed \
  --data $CEIL --n 150 --max-new 512 --max-rounds 30 --batch 12 \
  --out $OUT/eval_ceil_sft_lm.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== ceiling full: grpo_long_mixed ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_long_mixed \
  --data $CEIL --n 150 --max-new 512 --max-rounds 30 --batch 12 \
  --out $OUT/eval_ceil_grpo_lm.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo CEILING_LONG_MIXED_DONE
