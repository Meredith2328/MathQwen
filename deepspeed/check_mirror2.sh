#!/bin/bash
echo "=== tuna index has 2.7.1? ==="
curl -s -m 20 "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu128/" | grep -o 'torch-2\.7\.1[^"<]*' | sort -u | head -20
echo "=== aliyun index has 2.7.1? ==="
curl -s -m 20 "https://mirrors.aliyun.com/pytorch-wheels/cu128/" | grep -o 'torch-2\.7\.1[^"<]*' | sort -u | head -20
echo "=== sjtu index has 2.7.1? ==="
curl -s -m 20 "https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/" | grep -o 'torch-2\.7\.1[^"<]*' | sort -u | head -20
echo "=== speed test direct download.pytorch.org cudnn (15s) ==="
curl -s -m 15 -o /dev/null -w 'downloaded %{size_download} bytes rate %{speed_download}B/s\n' \
  "https://download.pytorch.org/whl/cu128/nvidia_cudnn_cu12-9.7.1.26-py3-none-manylinux_2_27_x86_64.whl"
