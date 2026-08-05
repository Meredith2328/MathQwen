#!/bin/bash
set -e
URL="https://files.pythonhosted.org/packages/c4/0b/957a223c71959497e96ed868acb2ec869170caa95a60a0edbab8909aa98b/nvidia_resiliency_ext-0.6.0-cp312-cp312-manylinux_2_39_x86_64.whl"
cd /mnt/data/wheels
curl -L -s --retry 3 -o nvidia_resiliency_ext-0.6.0-cp312.whl "$URL"
ls -la nvidia_resiliency_ext-0.6.0-cp312.whl
/mnt/data/envs/megatron/bin/pip install /mnt/data/wheels/nvidia_resiliency_ext-0.6.0-cp312.whl 2>&1 | tail -2
/mnt/data/envs/megatron/bin/python - <<'PY'
import nvidia_resiliency_ext
print("nvrx", getattr(nvidia_resiliency_ext, "__version__", "?"))
from megatron.bridge import AutoBridge
print("AutoBridge OK")
PY
