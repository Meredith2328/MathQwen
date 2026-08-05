#!/bin/bash
set -e
/mnt/data/envs/megatron/bin/pip install "/mnt/data/wheels/flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl" 2>&1 | tail -2
/mnt/data/envs/megatron/bin/python - <<'PY'
import torch
print("torch", torch.__version__)
import flash_attn
print("flash_attn", flash_attn.__version__)
from flash_attn import flash_attn_varlen_func
print("flash_attn_varlen_func OK")
PY
