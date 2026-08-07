#!/bin/bash
# Evaluate fixed Hard GRPO vs SFT reference on Hard test set.
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
OUT=/mnt/data/projects/chap11/results/agent_math
HARD=/mnt/data/projects/chap11/agent_math/data/test_hard.jsonl

echo "=== hard: sft_hard (reference) ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_hard \
  --data $HARD --n 120 --max-new 512 --max-rounds 6 --batch 12 \
  --out $OUT/eval_hard_sft_ref.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== hard: grpo_hard_fixed ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard_fixed \
  --data $HARD --n 120 --max-new 512 --max-rounds 6 --batch 12 \
  --out $OUT/eval_hard_grpo_fixed.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo HARD_FIXED_EVALS_DONE
