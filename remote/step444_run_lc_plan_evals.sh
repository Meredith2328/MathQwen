#!/bin/bash
# Evals for long-chain (calc) and planning (multitool) benchmarks.
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
OUT=/mnt/data/projects/chap11/results/agent_math
LC=/mnt/data/projects/chap11/agent_math/data/test_longchain.jsonl
PL=/mnt/data/projects/chap11/agent_math/data/test_planning.jsonl
mkdir -p logs

echo "=== longchain: base ==="
$PY $EV --task calc --data $LC --n 120 --max-new 512 --max-rounds 10 --batch 8 \
  --out $OUT/eval_lc_base.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== longchain: sft ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_longchain \
  --data $LC --n 120 --max-new 512 --max-rounds 10 --batch 8 \
  --out $OUT/eval_lc_sft.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== longchain: grpo ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_longchain \
  --data $LC --n 120 --max-new 512 --max-rounds 10 --batch 8 \
  --out $OUT/eval_lc_grpo.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== planning: base ==="
$PY $EV --task multitool --data $PL --n 120 --max-new 320 --max-rounds 6 --batch 10 \
  --out $OUT/eval_pl_base.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== planning: sft ==="
$PY $EV --task multitool --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_planning \
  --data $PL --n 120 --max-new 320 --max-rounds 6 --batch 10 \
  --out $OUT/eval_pl_sft.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== planning: grpo ==="
$PY $EV --task multitool --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_planning \
  --data $PL --n 120 --max-new 320 --max-rounds 6 --batch 10 \
  --out $OUT/eval_pl_grpo.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo LC_PLAN_EVALS_DONE
