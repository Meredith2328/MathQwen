#!/bin/bash
# test aggregate speed of 4 parallel 8MB range requests
W="https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl"
rm -f /tmp/chunk_*.bin
t0=$(date +%s)
for i in 0 1 2 3; do
  s=$((i * 8388608)); e=$((s + 8388607))
  curl -s --max-time 30 -r ${s}-${e} -o /tmp/chunk_$i.bin "$W" &
done
wait
t1=$(date +%s)
secs=$((t1 - t0)); [ $secs -lt 1 ] && secs=1
total=0
for i in 0 1 2 3; do sz=$(stat -c%s /tmp/chunk_$i.bin 2>/dev/null || echo 0); total=$((total + sz)); done
echo "4x8MB in ${secs}s -> $((total / 1024 / secs)) KB/s aggregate"
rm -f /tmp/chunk_*.bin
