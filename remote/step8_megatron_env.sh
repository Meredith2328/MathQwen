#!/bin/bash
set -e
echo "=== step8 megatron env $(date) ==="
export PATH=/mnt/data/miniconda3/bin:$PATH
PIP_MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"

if [ ! -x /mnt/data/envs/megatron/bin/python ]; then
  conda create -y -p /mnt/data/envs/megatron python=3.12 --override-channels -c conda-forge 2>&1 | tail -2
fi

/mnt/data/envs/megatron/bin/pip install $PIP_MIRROR "torch==2.9.0" --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -2

# populate bridge's megatron-core submodule from our Megatron-LM clone
if [ ! -d /mnt/data/projects/Megatron-Bridge/3rdparty/Megatron-LM/megatron ]; then
  mkdir -p /mnt/data/projects/Megatron-Bridge/3rdparty
  cp -r /mnt/data/projects/Megatron-LM /mnt/data/projects/Megatron-Bridge/3rdparty/Megatron-LM
fi

/mnt/data/envs/megatron/bin/pip install $PIP_MIRROR -e /mnt/data/projects/Megatron-Bridge 2>&1 | tail -4
/mnt/data/envs/megatron/bin/pip install $PIP_MIRROR \
  "nemo-run==0.10.0" flask-restful uvloop datasets evaluate einops sentencepiece uv \
  "numpy<3" 2>&1 | tail -2

echo "--- verify ---"
cd /mnt/data/projects/Megatron-Bridge
/mnt/data/envs/megatron/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cap", torch.cuda.get_device_capability(), torch.cuda.get_device_name(0))
from megatron.bridge import AutoBridge
print("AutoBridge OK")
PY
echo "=== step8 done $(date) ==="
