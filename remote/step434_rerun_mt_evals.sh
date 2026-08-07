#!/bin/bash
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
OUT=/mnt/data/projects/chap11/results/agent_math
MT=/mnt/data/projects/chap11/agent_math/data/test_multitool.jsonl
mkdir -p logs

echo "=== multitool: sft (fixed) ==="
$PY $EV --task multitool --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_multitool \
  --data $MT --n 100 --max-new 320 --max-rounds 4 --batch 10 \
  --out $OUT/eval_mt_sft.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo "=== multitool: grpo (fixed) ==="
$PY $EV --task multitool --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_multitool \
  --data $MT --n 100 --max-new 320 --max-rounds 4 --batch 10 \
  --out $OUT/eval_mt_grpo.json 2>&1 | grep -E "FINAL|Error" | tail -2

echo MT_EVALS_FIXED_DONE
