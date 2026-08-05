#!/bin/bash
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/original
MODEL=/mnt/data/models/Qwen3-0.6B
OUT=/mnt/data/projects/chap11/original/output/pipeline

echo "=== pipeline SFT+GRPO (100 samples, 2 epochs) $(date) ==="
bash /mnt/data/scripts/gpu_run.sh any1 \
  "/mnt/data/envs/ha/bin/python run_original.py pipeline --model $MODEL --root-dir $OUT --max-samples 100 --epochs 2 --batch-size 2"
echo "pipeline rc=$?"
echo "=== pipeline done $(date) ==="
