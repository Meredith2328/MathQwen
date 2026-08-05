#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
echo "=== aria2 ==="
which aria2c 2>/dev/null || echo no-aria2
echo "=== probe unsloth bnb-4bit repo ==="
timeout 60 /mnt/data/envs/ds/bin/python - <<'PY'
from huggingface_hub import HfApi
api = HfApi(endpoint="https://hf-mirror.com")
try:
    files = api.list_repo_files("unsloth/Qwen2.5-72B-Instruct-bnb-4bit")
    saf = [f for f in files if f.endswith(".safetensors")]
    print("repo OK, files:", len(files), "safetensors:", len(saf))
    print("sample:", saf[:3])
except Exception as e:
    print("probe failed:", repr(e)[:300])
PY
echo "=== disk check ==="
df -h / | tail -1
