#!/bin/bash
# SFT warmup (LoRA) on MultiApp-Agent train templates.
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_ENTITY=10pi-fudan-university-school-of-management
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/data/projects/chap11
LOG=/mnt/data/projects/chap11/logs/sft_ma.log
setsid bash -c "nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step502_ma_sft.py \
  --model /mnt/data/models/Qwen3-0.6B \
  --data /mnt/data/projects/chap11/ma_bench/data/train.jsonl \
  --tools /mnt/data/projects/chap11/ma_bench/data/tools_train.json \
  --out /mnt/data/projects/chap11/ma_bench/models/ma_sft \
  --epochs 3 --lr 1e-4 --max-length 8192 --batch 2 --grad-accum 8 \
  --exp ma_sft --wandb \
  > $LOG 2>&1 < /dev/null & echo \$! > /tmp/ma_sft_pid"
sleep 3
echo "sft pid: $(cat /tmp/ma_sft_pid)"
