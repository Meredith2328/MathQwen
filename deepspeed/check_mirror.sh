#!/bin/bash
for u in \
  "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" \
  "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu128/nvidia_cudnn_cu12-9.7.1.26-py3-none-manylinux_2_27_x86_64.whl" \
  "https://download.pytorch.org/whl/cu128/nvidia_cudnn_cu12-9.7.1.26-py3-none-manylinux_2_27_x86_64.whl" ; do
  echo "== $u"
  curl -sI -m 15 "$u" | head -4
done
echo "=== speed test tuna cudnn (12s) ==="
curl -s -m 12 -o /dev/null -w 'downloaded %{size_download} bytes in %{time_total}s rate %{speed_download}B/s\n' \
  "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu128/nvidia_cudnn_cu12-9.7.1.26-py3-none-manylinux_2_27_x86_64.whl"
