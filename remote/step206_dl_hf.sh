#!/bin/bash
# Download Qwen2.5-72B-Instruct bnb-4bit via huggingface_hub (XET disabled, resumable).
set -u
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
/mnt/data/envs/ds/bin/python - <<'PY'
import os, time
os.environ["HF_HOME"] = "/home/ubuntu/hf_cache"
from huggingface_hub import snapshot_download
print("start", time.strftime("%H:%M:%S"), flush=True)
p = snapshot_download(
    repo_id="unsloth/Qwen2.5-72B-Instruct-bnb-4bit",
    local_dir=None,  # standard HF cache layout
    max_workers=3,
)
print("done", time.strftime("%H:%M:%S"), p, flush=True)
PY
echo "=== disk ==="
du -sh /home/ubuntu/hf_cache
