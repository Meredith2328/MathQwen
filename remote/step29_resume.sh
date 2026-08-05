#!/bin/bash
set -u
echo "=== step29 resume $(date) ==="
PY=/mnt/data/miniconda3/bin/python
setsid nohup $PY /mnt/data/scripts/download_chunked.py \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" \
  /mnt/data/wheels/torch271cu128-cp310-chunk.whl 32 8 \
  > /tmp/chunk310b.log 2>&1 < /dev/null &
setsid nohup $PY /mnt/data/scripts/download_chunked.py \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.9.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl" \
  /mnt/data/wheels/torch290cu128-cp312-chunk.whl 32 8 \
  > /tmp/chunk312b.log 2>&1 < /dev/null &
echo launched
