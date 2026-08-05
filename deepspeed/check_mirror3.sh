#!/bin/bash
echo "=== speed test aliyun cudnn (15s) ==="
curl -s -m 15 -o /dev/null -w 'downloaded %{size_download} bytes rate %{speed_download}B/s\n' \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/nvidia_cudnn_cu12-9.7.1.26-py3-none-manylinux_2_27_x86_64.whl"
echo "=== aliyun cudnn wheel present in index? ==="
curl -s -m 20 "https://mirrors.aliyun.com/pytorch-wheels/cu128/" | grep -o 'nvidia_cudnn_cu12-9\.7\.1\.26[^"<]*' | sort -u | head
