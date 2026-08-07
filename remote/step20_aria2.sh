#!/bin/bash
set -e
echo "=== step20 aria2 download $(date) ==="
export DEBIAN_FRONTEND=noninteractive
which aria2c >/dev/null 2>&1 || (echo '${REMOTE_PASSWORD}' | sudo -S apt-get install -y aria2 > /tmp/apt_aria2.log 2>&1 && tail -2 /tmp/apt_aria2.log)
which aria2c
cd /mnt/data/wheels
aria2c -x16 -s16 --max-tries=0 --retry-wait=5 --continue=true \
  -o torch271cu128-cp310.whl \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" \
  > /tmp/aria2_cp310.log 2>&1 &
aria2c -x16 -s16 --max-tries=0 --retry-wait=5 --continue=true \
  -o torch290cu128-cp312.whl \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.9.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl" \
  > /tmp/aria2_cp312.log 2>&1 &
echo "aria2 started"
sleep 25
echo '--- aria2 logs ---'
tail -4 /tmp/aria2_cp310.log
tail -4 /tmp/aria2_cp312.log
ls -la /mnt/data/wheels/*.whl | grep -E 'torch271cu128-cp310.whl|torch290cu128-cp312.whl'
