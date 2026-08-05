#!/bin/bash
set -u
echo "=== step22 prep $(date) ==="
export PATH=/mnt/data/miniconda3/bin:$PATH
MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"

# 1) restart wheel downloads (resume) with long retries
cd /mnt/data/wheels
(
  for i in $(seq 1 100); do
    curl -L -C - --retry 5 --retry-delay 10 --max-time 600 -o torch271cu128-cp310.whl \
      "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" 2>/dev/null
    sz=$(stat -c%s torch271cu128-cp310.whl 2>/dev/null || echo 0)
    if [ "$sz" -gt 2800000000 ]; then echo "cp310 done $sz"; break; fi
    sleep 5
  done
) > /tmp/wheel_cp310.log 2>&1 &
(
  for i in $(seq 1 100); do
    curl -L -C - --retry 5 --retry-delay 10 --max-time 600 -o torch290cu128-cp312.whl \
      "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.9.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl" 2>/dev/null
    sz=$(stat -c%s torch290cu128-cp312.whl 2>/dev/null || echo 0)
    if [ "$sz" -gt 3000000000 ]; then echo "cp312 done $sz"; break; fi
    sleep 5
  done
) > /tmp/wheel_cp312.log 2>&1 &
echo "wheel downloads restarted"

# 2) create verl env (python 3.12) - fast from conda-forge
if [ ! -x /mnt/data/envs/verl/bin/python ]; then
  echo "creating verl env..."
  conda create -y -p /mnt/data/envs/verl python=3.12 --override-channels -c conda-forge 2>&1 | tail -2
fi

# 3) megatron: populate 3rdparty + install small deps
if [ ! -d /mnt/data/projects/Megatron-Bridge/3rdparty/Megatron-LM/megatron ]; then
  mkdir -p /mnt/data/projects/Megatron-Bridge/3rdparty
  cp -r /mnt/data/projects/Megatron-LM /mnt/data/projects/Megatron-Bridge/3rdparty/Megatron-LM
  echo "3rdparty populated"
fi
/mnt/data/envs/megatron/bin/pip install $MIRROR \
  "nemo-run==0.10.0" flask-restful uvloop datasets evaluate einops sentencepiece uv "numpy<3" 2>&1 | tail -2

echo "=== step22 done $(date) ==="
