#!/bin/bash
set -u
echo "=== step13 download wheels $(date) ==="
mkdir -p /mnt/data/wheels
cd /mnt/data/wheels

dl() {
  local url=$1; local out=$2
  for i in 1 2 3 4 5; do
    echo "[$out] attempt $i $(date +%H:%M:%S)"
    curl -L -C - --retry 3 --retry-delay 5 -o "$out" "$url" 2>&1 | tail -1
    if [ -f "$out" ] && [ $(stat -c%s "$out") -gt 100000000 ]; then
      echo "[$out] OK size=$(stat -c%s "$out")"
      return 0
    fi
  done
  echo "[$out] FAILED"
  return 1
}

dl "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" torch271cu128-cp310.whl &
P1=$!
dl "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" torch271cu128-cp310-ds.whl &
P2=$!
dl "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.9.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl" torch290cu128-cp312.whl &
P3=$!
wait $P1 $P2 $P3
echo "=== wheels ==="
ls -la /mnt/data/wheels
echo "=== step13 done $(date) ==="
