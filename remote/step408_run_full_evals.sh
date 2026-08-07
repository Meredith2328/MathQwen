#!/bin/bash
# Full serial eval suite for Experiment 2 (one job at a time).
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
EV=/mnt/data/scripts/step400_agent_eval_v2.py
OUT=/mnt/data/projects/chap11/results/agent_math
AGENT_DATA=/mnt/data/projects/chap11/agent/data/test.jsonl
CALC_DATA=/mnt/data/projects/chap11/agent_math/data/test.jsonl
MS_DATA=/mnt/data/projects/chap11/agent_math/data/test_multistep.jsonl
BASE=/mnt/data/models/Qwen3-0.6B
GRPO60=/mnt/data/projects/chap11/agent_math/models/agent_math_grpo
GRPO30=/mnt/data/projects/chap11/agent_math/models/agent_math_grpo/checkpoint-30
SFT=/mnt/data/projects/chap11/agent_math/models/agent_sft_multistep
GRPO2=/mnt/data/projects/chap11/agent_math/models/agent_grpo_multistep
mkdir -p logs

echo "=========== 1) easy calc test (100) ==========="
$PY $EV --task calc --data $CALC_DATA --n 100 --max-new 320 --max-rounds 3 --batch 16 --out $OUT/eval_easy_base.json 2>&1 | grep FINAL
$PY $EV --task calc --adapter $GRPO60 --data $CALC_DATA --n 100 --max-new 320 --max-rounds 3 --batch 16 --out $OUT/eval_easy_grpo60.json 2>&1 | grep FINAL
$PY $EV --task calc --adapter $GRPO30 --data $CALC_DATA --n 100 --max-new 320 --max-rounds 3 --batch 16 --out $OUT/eval_easy_grpo30.json 2>&1 | grep FINAL
$PY $EV --task calc --adapter $SFT --data $CALC_DATA --n 100 --max-new 320 --max-rounds 3 --batch 16 --out $OUT/eval_easy_sft.json 2>&1 | grep FINAL
$PY $EV --task calc --adapter $GRPO2 --data $CALC_DATA --n 100 --max-new 320 --max-rounds 3 --batch 16 --out $OUT/eval_easy_grpo2.json 2>&1 | grep FINAL

echo "=========== 2) multi-step calc test (120) ==========="
$PY $EV --task calc --data $MS_DATA --n 120 --max-new 512 --max-rounds 4 --batch 12 --out $OUT/eval_ms_base.json 2>&1 | grep FINAL
$PY $EV --task calc --adapter $SFT --data $MS_DATA --n 120 --max-new 512 --max-rounds 4 --batch 12 --out $OUT/eval_ms_sft.json 2>&1 | grep FINAL
$PY $EV --task calc --adapter $GRPO2 --data $MS_DATA --n 120 --max-new 512 --max-rounds 4 --batch 12 --out $OUT/eval_ms_grpo2.json 2>&1 | grep FINAL

echo "=========== 3) 12-tool transfer (150) ==========="
$PY $EV --task toolcall2 --data $AGENT_DATA --n 150 --max-new 200 --batch 30 --out $OUT/eval_agent_base.json 2>&1 | grep FINAL
$PY $EV --task toolcall2 --adapter $SFT --data $AGENT_DATA --n 150 --max-new 200 --batch 30 --out $OUT/eval_agent_sft.json 2>&1 | grep FINAL
$PY $EV --task toolcall2 --adapter $GRPO2 --data $AGENT_DATA --n 150 --max-new 200 --batch 30 --out $OUT/eval_agent_grpo2.json 2>&1 | grep FINAL

echo ALL_EVALS_DONE
