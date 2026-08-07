#!/bin/bash
set -u
pkill -f 'pypi.tuna.tsinghua.edu.cn' 2>/dev/null
sleep 1
export PATH=/mnt/data/miniconda3/bin:$PATH
setsid bash -c 'nohup /mnt/data/envs/ds/bin/python -m pip install -q -i https://mirrors.aliyun.com/pypi/simple/ \
  "transformers==5.14.1" "trl==1.9.2" "peft==0.20.0" "accelerate==1.14.0" \
  "datasets==5.0.1" "bitsandbytes==0.50.0" "deepspeed==0.19.3" "wandb==0.28.1" \
  "numpy==2.2.6" "tokenizers==0.22.2" "safetensors==0.8.0" \
  "sentencepiece" "einops" "typing_extensions" "sympy" "nvidia-nvtx-cu12==12.8.90" \
  "triton==3.6.0" > /mnt/data/logs_setup_deps.log 2>&1 < /dev/null & echo $! > /tmp/deps_pid'
sleep 3
echo "deps pid: $(cat /tmp/deps_pid 2>/dev/null)"
