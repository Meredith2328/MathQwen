#!/bin/bash
# grpo_longchain on the FULL ceiling test (150 samples, incl. 20/24-step and sums).
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
OUT=/mnt/data/projects/chap11/results/agent_math
CEIL=/mnt/data/projects/chap11/agent_math/data/test_ceiling.jsonl
mkdir -p logs

echo "=== ceiling full: grpo_longchain ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_longchain \
  --data $CEIL --n 150 --max-new 512 --max-rounds 30 --batch 12 \
  --out $OUT/eval_ceil_grpo_lc_full.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo GRPO_FULL_CEIL_DONE
