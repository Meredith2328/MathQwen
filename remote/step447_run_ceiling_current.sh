#!/bin/bash
# Ceiling sweep on existing models: sft_hard (4-5 steps), sft_longchain (6-8), grpo_longchain.
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
OUT=/mnt/data/projects/chap11/results/agent_math
CEIL=/mnt/data/projects/chap11/agent_math/data/test_ceil_current.jsonl
CEIL_HARD=/mnt/data/projects/chap11/agent_math/data/test_ceil_hard.jsonl
mkdir -p logs

echo "=== ceiling: sft_hard ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_hard \
  --data $CEIL_HARD --n 48 --max-new 512 --max-rounds 16 --batch 12 \
  --out $OUT/eval_ceil_sft_hard.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== ceiling: sft_longchain ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_longchain \
  --data $CEIL --n 84 --max-new 512 --max-rounds 20 --batch 12 \
  --out $OUT/eval_ceil_sft_lc.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== ceiling: grpo_longchain ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_longchain \
  --data $CEIL --n 84 --max-new 512 --max-rounds 20 --batch 12 \
  --out $OUT/eval_ceil_grpo_lc.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo CEILING_CURRENT_DONE
