#!/bin/bash
set -e
mv /mnt/data/wheels/nvidia_resiliency_ext-0.6.0-cp312.whl \
   "/mnt/data/wheels/nvidia_resiliency_ext-0.6.0-cp312-cp312-manylinux_2_39_x86_64.whl"
/mnt/data/envs/megatron/bin/pip install "/mnt/data/wheels/nvidia_resiliency_ext-0.6.0-cp312-cp312-manylinux_2_39_x86_64.whl" 2>&1 | tail -2
/mnt/data/envs/megatron/bin/python - <<'PY'
from megatron.bridge import AutoBridge
print("AutoBridge OK")
PY
