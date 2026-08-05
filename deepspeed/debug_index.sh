#!/bin/bash
INDEX="https://mirrors.aliyun.com/pytorch-wheels/cu128"
for pkg in nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12 nvidia-cufft-cu12 nvidia-nccl-cu12 nvidia-cusolver-cu12; do
  echo "===== $pkg ====="
  curl -s -m 30 "$INDEX/$pkg/" | grep -oE 'href="[^"]+"' | head -12
done
