#!/bin/bash
# measure download speed of the same torch wheel from multiple mirrors (first 12MB)
URL_BASE_ALI="https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl"
URL_BASE_TENCENT="https://mirrors.cloud.tencent.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl"
URL_BASE_HW="https://mirrors.huaweicloud.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl"
URL_BASE_SUSTECH="https://mirrors.sustech.edu.cn/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl"

speed() {
  local url=$1; local name=$2
  local t0=$(date +%s)
  curl -L -s --max-time 30 -r 0-12582911 -o /tmp/spd_$name.bin "$url"
  local t1=$(date +%s)
  local size=$(stat -c%s /tmp/spd_$name.bin 2>/dev/null || echo 0)
  local secs=$((t1 - t0)); [ $secs -lt 1 ] && secs=1
  echo "$name: ${size} bytes in ${secs}s = $((size / 1024 / secs)) KB/s"
  rm -f /tmp/spd_$name.bin
}

speed "$URL_BASE_ALI" ali
speed "$URL_BASE_TENCENT" tencent
speed "$URL_BASE_HW" hw
speed "$URL_BASE_SUSTECH" sustech
