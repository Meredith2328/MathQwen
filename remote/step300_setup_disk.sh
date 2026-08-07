#!/bin/bash
# Stage 1: format+mount data disk, install Miniconda.
set -u
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
echo "${REMOTE_PASSWORD}" | sudo -S bash -c '
set -e
if ! grep -q " /mnt/data " /etc/fstab; then
  mkfs.ext4 -F /dev/vdb
  mkdir -p /mnt/data
  mount /dev/vdb /mnt/data
  echo "/dev/vdb /mnt/data ext4 defaults 0 2" >> /etc/fstab
fi
df -h /mnt/data
'

if [ ! -x /mnt/data/miniconda3/bin/conda ]; then
  cd /tmp
  wget -q https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
  bash miniconda.sh -b -p /mnt/data/miniconda3
  /mnt/data/miniconda3/bin/conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
  /mnt/data/miniconda3/bin/conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free
  /mnt/data/miniconda3/bin/conda config --set channel_priority flexible
fi
echo "=== done stage1 ==="
df -h /mnt/data | tail -1
/mnt/data/miniconda3/bin/conda --version 2>/dev/null
