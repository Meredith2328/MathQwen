#!/bin/bash
set -u
echo "=== step11 fix torch $(date) ==="
ALI="https://mirrors.aliyun.com/pytorch-wheels/cu128"
MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"

# kill stale pip installs that may corrupt envs (same-env concurrent pip is forbidden)
pkill -f 'pip install' || true
sleep 2

install_torch() {
  local env=$1; local url=$2
  echo "--- $env torch ---"
  /mnt/data/envs/$env/bin/pip install "$url" 2>&1 | tail -3
  /mnt/data/envs/$env/bin/python -c 'import torch; print("OK", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_capability())'
}

install_torch ha "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" &
P1=$!
install_torch ds "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" &
P2=$!
install_torch megatron "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.9.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl" &
P3=$!
wait $P1 $P2 $P3

echo "=== ha deps ==="
/mnt/data/envs/ha/bin/pip install $MIRROR "hello-agents[rl]==0.2.5" 2>&1 | tail -3
echo "=== ds deps ==="
/mnt/data/envs/ds/bin/pip install $MIRROR \
  "accelerate>=1.0.0" "deepspeed>=0.16.0" "trl>=0.15.0" "transformers>=4.46.0" \
  "datasets>=2.20.0" "peft>=0.13.0" "bitsandbytes>=0.44.0" "wandb" "tensorboard" \
  "hf_transfer" "sentencepiece" "protobuf" 2>&1 | tail -3
echo "=== step11 done $(date) ==="
