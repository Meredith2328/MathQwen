#!/bin/bash
set -e
echo "=== step80 downgrade torch + flash-attn $(date) ==="
W="/mnt/data/wheels/torch-2.10.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl"
/mnt/data/envs/megatron/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "$W" 2>&1 | tail -3
/mnt/data/envs/megatron/bin/pip install "/mnt/data/wheels/flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl" 2>&1 | tail -1
/mnt/data/envs/megatron/bin/python - <<'PY'
import torch
print("torch", torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())
import flash_attn
print("flash_attn", flash_attn.__version__)
from flash_attn import flash_attn_varlen_func
print("flash_attn_varlen_func OK")
PY
echo "=== step80 done $(date) ==="
