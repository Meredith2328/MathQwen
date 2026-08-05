#!/bin/bash
WHEEL="nvidia_cudnn_cu12-9.7.1.26-py3-none-manylinux_2_27_x86_64.whl"
for base in \
  "https://mirrors.cloud.tencent.com/pytorch-wheels/cu128" \
  "https://mirror.baidu.com/pytorch-wheels/cu128" \
  "https://mirrors.ustc.edu.cn/pytorch-wheels/cu128" \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128" ; do
  echo "== $base"
  curl -s -m 12 -o /dev/null -w '  rate %{speed_download}B/s bytes %{size_download}\n' "$base/$WHEEL"
done
