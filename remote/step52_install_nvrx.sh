#!/bin/bash
set -e
/mnt/data/envs/megatron/bin/pip install --index-url https://pypi.org/simple 'nvidia-resiliency-ext==0.6.0' 2>&1 | tail -2
/mnt/data/envs/megatron/bin/python - <<'PY'
import nvidia_resiliency_ext
print("nvrx", getattr(nvidia_resiliency_ext, "__version__", "?"))
from megatron.bridge import AutoBridge
print("AutoBridge OK")
PY
