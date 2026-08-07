#!/bin/bash
# On the OLD box: bundle the pinned ds-env wheels (with deps) for transfer.
set -u
mkdir -p /mnt/data/wheels_bundle
cd /mnt/data/wheels_bundle
/mnt/data/envs/ds/bin/python -m pip download -d /mnt/data/wheels_bundle \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "transformers==5.14.1" "trl==1.9.2" "peft==0.20.0" "accelerate==1.14.0" \
  "datasets==5.0.1" "bitsandbytes==0.50.0" "deepspeed==0.19.3" "wandb==0.28.1" \
  "numpy==2.2.6" "tokenizers==0.22.2" "safetensors==0.8.0" \
  "sentencepiece" "einops" "typing_extensions" "sympy" \
  "nvidia-cudnn-cu12" "nvidia-cublas-cu12" "nvidia-cufft-cu12" "nvidia-cusparse-cu12" \
  "nvidia-cusolver-cu12" "nvidia-nccl-cu12" "nvidia-nvjitlink-cu12" "nvidia-nvtx-cu12" \
  "nvidia-cuda-runtime-cu12" "triton==3.6.0" 2>&1 | tail -5
ls /mnt/data/wheels_bundle/*.whl | wc -l
du -sh /mnt/data/wheels_bundle
tar czf /tmp/wheels_bundle.tar.gz -C /mnt/data wheels_bundle
ls -la /tmp/wheels_bundle.tar.gz
echo "=== BUNDLE_OK ==="
