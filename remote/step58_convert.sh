#!/bin/bash
set -e
export PATH=/mnt/data/envs/megatron/bin:/mnt/data/miniconda3/bin:$PATH
export VIRTUAL_ENV=/mnt/data/envs/megatron
export HF_HOME=/mnt/data/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
echo "=== step58 convert HF->Megatron $(date) ==="
mkdir -p /mnt/data/projects/chap11/megatron/ckpt
cd /mnt/data/projects/Megatron-Bridge
bash scripts/conversion/convert.sh import \
  --hf-model /mnt/data/models/Qwen3-0.6B \
  --megatron-path /mnt/data/projects/chap11/megatron/ckpt/qwen3_0_6b_mcore 2>&1 | tail -25
echo "--- ckpt ---"
find /mnt/data/projects/chap11/megatron/ckpt/qwen3_0_6b_mcore -maxdepth 2 | head -20
echo "=== step58 done $(date) ==="
