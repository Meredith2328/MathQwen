#!/bin/bash
# Length-hint probe: does telling the model the exact step count lift weak lengths?
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
OUT=/mnt/data/projects/chap11/results/agent_math
PROBE=/mnt/data/projects/chap11/agent_math/data/test_hint_probe.jsonl
mkdir -p logs

echo "=== hint probe: grpo_28 no-hint (baseline) ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_28 \
  --data $PROBE --n 75 --max-new 512 --max-rounds 32 --batch 8 \
  --out $OUT/eval_hint_grpo28_none.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== hint probe: grpo_28 with length hint ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_28 \
  --data $PROBE --n 75 --max-new 512 --max-rounds 32 --batch 8 --length-hint \
  --out $OUT/eval_hint_grpo28_hint.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== hint probe: grpo_lm (8-20) with length hint ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_long_mixed \
  --data $PROBE --n 75 --max-new 512 --max-rounds 32 --batch 8 --length-hint \
  --out $OUT/eval_hint_grpolm_hint.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo HINT_PROBE_DONE
