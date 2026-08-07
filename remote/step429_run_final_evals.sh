#!/bin/bash
# Final evals: ablations on Hard + multi-tool models.
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
OUT=/mnt/data/projects/chap11/results/agent_math
HARD=/mnt/data/projects/chap11/agent_math/data/test_hard.jsonl
MT=/mnt/data/projects/chap11/agent_math/data/test_multitool.jsonl
mkdir -p logs

echo "=== hard: outcome ablation ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard_outcome \
  --data $HARD --n 120 --max-new 512 --max-rounds 6 --batch 12 \
  --out $OUT/eval_hard_outcome.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== hard: cold-start ablation ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard_cold \
  --data $HARD --n 120 --max-new 512 --max-rounds 6 --batch 12 \
  --out $OUT/eval_hard_cold.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== multitool: base ==="
$PY $EV --task multitool --data $MT --n 100 --max-new 320 --max-rounds 4 --batch 10 \
  --out $OUT/eval_mt_base.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== multitool: sft ==="
$PY $EV --task multitool --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_multitool \
  --data $MT --n 100 --max-new 320 --max-rounds 4 --batch 10 \
  --out $OUT/eval_mt_sft.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== multitool: grpo ==="
$PY $EV --task multitool --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_multitool \
  --data $MT --n 100 --max-new 320 --max-rounds 4 --batch 10 \
  --out $OUT/eval_mt_grpo.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo FINAL_EVALS_DONE
