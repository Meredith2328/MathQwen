#!/bin/bash
# Install DeepSpeed-track deps after torch is in place (mirrors: aliyun pypi first).
set -u
export PATH=/mnt/data/miniconda3/bin:$PATH
echo "=== step11 ds deps $(date) ==="
/mnt/data/envs/ds/bin/pip install --timeout 60 --retries 10 \
  -i https://mirrors.aliyun.com/pypi/simple \
  --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  "accelerate>=1.0.0" "deepspeed>=0.16.0" "trl>=0.15.0" "transformers>=4.46.0" \
  "datasets>=2.20.0" "peft>=0.13.0" "bitsandbytes>=0.44.0" "wandb" "tensorboard" \
  "hf_transfer" "sentencepiece" "protobuf" 2>&1 | tee /mnt/data/logs/ds_deps_install.log | tail -5
echo "=== step11 done $(date) ==="
