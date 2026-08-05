#!/bin/bash
set -u
echo "=== step76 verl env $(date) ==="
PIP=/mnt/data/envs/verl/bin/pip
$PIP install -i https://pypi.tuna.tsinghua.edu.cn/simple -e /mnt/data/projects/verl 2>&1 | tail -3
$PIP install -i https://pypi.tuna.tsinghua.edu.cn/simple vllm 2>&1 | tail -3
/mnt/data/envs/verl/bin/python - <<'PY'
import torch
print("torch", torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())
try:
    import vllm
    print("vllm", vllm.__version__)
except Exception as e:
    print("vllm import fail:", e)
try:
    import verl
    print("verl OK")
except Exception as e:
    print("verl import fail:", e)
PY
echo "=== step76 done $(date) ==="
