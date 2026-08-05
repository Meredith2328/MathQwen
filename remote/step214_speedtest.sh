#!/bin/bash
set -u
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
echo "=== hf_transfer installed? ==="
/mnt/data/envs/ds/bin/python -c "import hf_transfer; print('hf_transfer', hf_transfer.__version__)" 2>&1 | tail -1
echo "=== measure 10s download ==="
timeout 30 /mnt/data/envs/ds/bin/python - <<'PY'
import os, time, urllib.request
os.environ["HF_ENDPOINT"]="https://hf-mirror.com"
url="https://hf-mirror.com/unsloth/Qwen2.5-72B-Instruct-bnb-4bit/resolve/main/model-00001-of-00009.safetensors"
req=urllib.request.Request(url, headers={"User-Agent":"curl/8"})
r=urllib.request.urlopen(req, timeout=25)
total=0; t0=time.time()
while time.time()-t0 < 10:
    chunk=r.read(1<<20)
    if not chunk: break
    total+=len(chunk)
dt=time.time()-t0
print(f"downloaded {total/1e6:.1f} MB in {dt:.1f}s -> {total/1e6/dt:.1f} MB/s")
PY
