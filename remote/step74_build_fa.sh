#!/bin/bash
set -u
echo "=== step74 build flash-attn $(date) ==="
export PATH=/mnt/data/envs/megatron/bin:$PATH
PIP=/mnt/data/envs/megatron/bin/pip

$PIP install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "nvidia-cuda-nvcc==13.3.73" ninja pybind11 packaging setuptools wheel 2>&1 | tail -2

NVCC_PKG=/mnt/data/envs/megatron/lib/python3.12/site-packages/nvidia/cu13
export CUDA_HOME=$NVCC_PKG
export FLASH_ATTENTION_FORCE_BUILD=TRUE
ln -sf $NVCC_PKG/bin/nvcc /mnt/data/envs/megatron/bin/nvcc
export PATH=$NVCC_PKG/bin:$PATH
ls -la $NVCC_PKG/bin/nvcc
$NVCC_PKG/bin/nvcc --version | tail -1
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS=8

cd /mnt/data/wheels
$PIP install --no-build-isolation ./flash_attn-2.8.3.tar.gz
/mnt/data/envs/megatron/bin/python - <<'PY'
import flash_attn
print("flash_attn", flash_attn.__version__)
from flash_attn import flash_attn_varlen_func
print("flash_attn_varlen_func OK")
PY
echo "=== step74 done $(date) ==="
