#!/bin/bash
set -eu
pkill -f 'pip install' 2>/dev/null
sleep 2
/mnt/data/envs/ds/bin/python -m pip install -i https://mirrors.aliyun.com/pypi/simple/ \
  "transformers==5.14.1" "trl==1.9.2" "peft==0.20.0" "accelerate==1.14.0" \
  "datasets==5.0.1" "numpy==2.2.6" "tokenizers==0.22.2" "safetensors==0.8.0" \
  "wandb==0.28.1" "sentencepiece" "einops" "typing_extensions" 2>&1 | tail -5
echo "=== BATCH1_DONE ==="
