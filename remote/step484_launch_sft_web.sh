#!/bin/bash
# Leak-ablation SFT: train WITH the held-out web app (proves benchmark learnability).
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_ENTITY=10pi-fudan-university-school-of-management
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/data/projects/chap11
D=ma_bench/data
cat $D/train.jsonl $D/train_web.jsonl > $D/train_with_web.jsonl
mkdir -p logs
setsid bash -c "nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step502_ma_sft.py \
  --model /mnt/data/models/Qwen3-0.6B \
  --data $D/train_with_web.jsonl \
  --tools $D/tools_train_web.json \
  --out ma_bench/models/ma_sft_web \
  --epochs 3 --lr 1e-4 --max-length 8192 --batch 2 --grad-accum 8 \
  --exp ma_sft_web --wandb \
  > logs/sft_ma_web.log 2>&1 < /dev/null & echo \$! > /tmp/ma_sft_web_pid"
sleep 3
echo "sft web pid: $(cat /tmp/ma_sft_web_pid)"
