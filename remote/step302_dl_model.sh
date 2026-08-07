#!/bin/bash
# Download Qwen3-0.6B to /mnt/data/models (hf-mirror).
set -u
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HOME=/mnt/data/hf_cache
mkdir -p /mnt/data/models /mnt/data/hf_cache
/mnt/data/envs/ds/bin/python - <<'PY'
import os, time
os.environ["HF_HOME"] = "/mnt/data/hf_cache"
from huggingface_hub import snapshot_download
print("dl start", time.strftime("%H:%M:%S"), flush=True)
p = snapshot_download(repo_id="Qwen/Qwen3-0.6B", local_dir="/mnt/data/models/Qwen3-0.6B", max_workers=3)
print("dl done", time.strftime("%H:%M:%S"), p, flush=True)
PY
du -sh /mnt/data/models/Qwen3-0.6B
echo "=== MODEL_READY ==="
