#!/bin/bash
set -u
echo "=== step27 chunk downloads $(date) ==="
pkill -f 'dl310.sh' 2>/dev/null || true
pkill -f 'dl312.sh' 2>/dev/null || true
pkill -f 'curl -L -C' 2>/dev/null || true
sleep 2
PY=/mnt/data/miniconda3/bin/python

setsid nohup $PY /mnt/data/scripts/download_chunked.py \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" \
  /mnt/data/wheels/torch271cu128-cp310-chunk.whl 32 8 \
  > /tmp/chunk310.log 2>&1 < /dev/null &
setsid nohup $PY /mnt/data/scripts/download_chunked.py \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.9.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl" \
  /mnt/data/wheels/torch290cu128-cp312-chunk.whl 32 8 \
  > /tmp/chunk312.log 2>&1 < /dev/null &
echo "launched chunk downloads"
sleep 60
echo '--- chunk310 log ---'
tail -4 /tmp/chunk310.log
echo '--- chunk312 log ---'
tail -4 /tmp/chunk312.log
