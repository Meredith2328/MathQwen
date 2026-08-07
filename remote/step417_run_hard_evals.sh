#!/bin/bash
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
OUT=/mnt/data/projects/chap11/results/agent_math
HARD=/mnt/data/projects/chap11/agent_math/data/test_hard.jsonl
mkdir -p logs

echo "=== hard: sft_hard ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_hard \
  --data $HARD --n 120 --max-new 512 --max-rounds 6 --batch 12 \
  --out $OUT/eval_hard_sft_hard.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== hard: grpo_hard ckpt30 ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard/checkpoint-30 \
  --data $HARD --n 120 --max-new 512 --max-rounds 6 --batch 12 \
  --out $OUT/eval_hard_grpohard30.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== hard: grpo_hard ckpt60 ==="
$PY $EV --task calc --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard \
  --data $HARD --n 120 --max-new 512 --max-rounds 6 --batch 12 \
  --out $OUT/eval_hard_grpohard60.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo HARD_EVALS_DONE
