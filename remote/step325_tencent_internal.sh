#!/bin/bash
U="transformers/transformers-5.14.1-py3-none-any.whl"
for m in "https://mirrors.tencentyun.com/pypi/simple" "https://mirrors.cloud.tencent.com/pypi/simple"; do
  echo -n "$m : "
  timeout 20 curl -s -o /dev/null -w '%{speed_download} B/s\n' -L "$m/$U"
done
echo "=== also test aliyun wheel from a big nvidia package (cudnn) ==="
timeout 20 curl -s -o /dev/null -w '%{speed_download} B/s\n' -L 'https://mirrors.aliyun.com/pytorch-wheels/cu128/nvidia_cudnn-9.12.0%2Bcu12-cp310-cp310-manylinux_2_28_x86_64.whl' 2>/dev/null || true
