#!/bin/bash
speed() {
  local url=$1; local name=$2
  local t0=$(date +%s)
  curl -L -s --max-time 20 -r 0-4194303 -o /tmp/m_$name.bin "$url"
  local rc=$?
  local t1=$(date +%s)
  local size=$(stat -c%s /tmp/m_$name.bin 2>/dev/null || echo 0)
  local secs=$((t1 - t0)); [ $secs -lt 1 ] && secs=1
  echo "$name rc=$rc size=$size KB/s=$((size / 1024 / secs))"
  rm -f /tmp/m_$name.bin
}

W="torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl"
speed "https://mirrors.aliyun.com/pytorch-wheels/cu128/$W" ali
speed "https://mirror.nju.edu.cn/pytorch-wheels/cu128/$W" nju
speed "https://mirrors.bfsu.edu.cn/pytorch-wheels/cu128/$W" bfsu
speed "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu128/$W" tuna
speed "https://download.pytorch.org/whl/cu128/$W" pytorchorg
speed "https://mirrors.cloud.tencent.com/pytorch-wheels/cu128/$W" tencent
echo '--- TUNA pytorch-wheels listing ---'
curl -s --max-time 20 https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/ | grep -oE 'href="[^"]*"' | head -30
