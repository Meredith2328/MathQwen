#!/bin/bash
source /mnt/data/scripts/env.sh
PY=/mnt/data/envs/ha/bin/python
EVAL=/mnt/data/projects/chap11/common/gsm8k_eval.py
echo "--- baseline n=5 ---"
$PY $EVAL --model /mnt/data/models/Qwen3-0.6B --n 5 --max-new-tokens 128 --out /tmp/eval_baseline.json
echo "--- pipeline_grpo adapter n=5 ---"
$PY $EVAL --model /mnt/data/models/Qwen3-0.6B --adapter /mnt/data/projects/chap11/original/output/pipeline/grpo_model --n 5 --max-new-tokens 128 --out /tmp/eval_pgrpo.json
