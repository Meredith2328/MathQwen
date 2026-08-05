#!/bin/bash
speed() {
  local url=$1; local name=$2
  local t0=$(date +%s)
  curl -L -s --max-time 25 -r 0-8388607 -o /tmp/spd2_$name.bin "$url"
  local rc=$?
  local t1=$(date +%s)
  local size=$(stat -c%s /tmp/spd2_$name.bin 2>/dev/null || echo 0)
  local secs=$((t1 - t0)); [ $secs -lt 1 ] && secs=1
  echo "$name rc=$rc: ${size} bytes in ${secs}s = $((size / 1024 / secs)) KB/s"
  rm -f /tmp/spd2_$name.bin
}

speed "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" ali271
speed "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" tuna271
speed "https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" sjtu271
speed "https://mirrors.ustc.edu.cn/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" ustc271
echo '--- curl procs state ---'
ps aux | grep -E 'curl -L -C' | grep -v grep | head -4
