#!/bin/bash
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/original
MODEL=/mnt/data/models/Qwen3-0.6B
OUT=/mnt/data/projects/chap11/original/output/quick_test

echo "=== SFT quick test $(date) ==="
bash /mnt/data/scripts/gpu_run.sh any1 \
  "/mnt/data/envs/ha/bin/python run_original.py sft --model $MODEL --out-dir $OUT/sft --max-samples 10 --epochs 1 --batch-size 2"
echo "SFT rc=$?"

echo "=== GRPO quick test $(date) ==="
bash /mnt/data/scripts/gpu_run.sh any1 \
  "/mnt/data/envs/ha/bin/python run_original.py grpo --model $MODEL --out-dir $OUT/grpo --max-samples 5 --epochs 1 --batch-size 2 --reward accuracy"
echo "GRPO rc=$?"

echo "=== quick test done $(date) ==="
