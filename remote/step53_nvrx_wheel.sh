#!/bin/bash
set -e
/mnt/data/miniconda3/bin/python - <<'PY' > /tmp/nvrx_url.txt
import requests, json
r = requests.get("https://pypi.org/pypi/nvidia-resiliency-ext/0.6.0/json", timeout=60)
d = r.json()
for f in d["urls"]:
    if f["filename"].endswith(".whl") and "py3-none" in f["filename"]:
        print(f["url"])
        break
PY
URL=$(head -1 /tmp/nvrx_url.txt)
echo "url: $URL"
cd /mnt/data/wheels
curl -L -s --retry 3 -o nvidia_resiliency_ext-0.6.0-py3-none-any.whl "$URL"
ls -la nvidia_resiliency_ext-0.6.0-py3-none-any.whl
/mnt/data/envs/megatron/bin/pip install /mnt/data/wheels/nvidia_resiliency_ext-0.6.0-py3-none-any.whl 2>&1 | tail -2
/mnt/data/envs/megatron/bin/python - <<'PY'
import nvidia_resiliency_ext
print("nvrx", getattr(nvidia_resiliency_ext, "__version__", "?"))
from megatron.bridge import AutoBridge
print("AutoBridge OK")
PY
