#!/bin/bash
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
OUT=/mnt/data/projects/chap11/results/agent_math
HARD=/mnt/data/projects/chap11/agent_math/data/test_hard.jsonl
mkdir -p logs

echo "=== grpo30 easy rerun ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_math_grpo/checkpoint-30 \
  --data /mnt/data/projects/chap11/agent_math/data/test.jsonl --n 100 --max-new 320 --max-rounds 3 --batch 16 \
  --out $OUT/eval_easy_grpo30.json 2>&1 | grep -E "FINAL|Error|Traceback" | tail -3

echo "=== hard test: base ==="
$PY $EV --task calc --data $HARD --n 120 --max-new 512 --max-rounds 6 --batch 12 \
  --out $OUT/eval_hard_base.json 2>&1 | grep -E "FINAL|Error|Traceback" | tail -3

echo "=== hard test: sft_multistep ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_multistep \
  --data $HARD --n 120 --max-new 512 --max-rounds 6 --batch 12 \
  --out $OUT/eval_hard_sft.json 2>&1 | grep -E "FINAL|Error|Traceback" | tail -3

echo "=== hard test: grpo2 ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_multistep \
  --data $HARD --n 120 --max-new 512 --max-rounds 6 --batch 12 \
  --out $OUT/eval_hard_grpo2.json 2>&1 | grep -E "FINAL|Error|Traceback" | tail -3

echo HARD_BASELINES_DONE
