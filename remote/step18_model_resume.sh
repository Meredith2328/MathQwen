#!/bin/bash
set -e
export PATH=/mnt/data/miniconda3/bin:$PATH
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HOME=/mnt/data/hf_cache
echo "=== resume Qwen3-0.6B $(date) ==="
/mnt/data/miniconda3/bin/python - <<'PY'
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="Qwen/Qwen3-0.6B", local_dir="/mnt/data/models/Qwen3-0.6B")
import glob
files = sorted(glob.glob("/mnt/data/models/Qwen3-0.6B/*"))
print("files:", len(files))
for f in files:
    print(" ", f)
PY
echo "=== done $(date) ==="
