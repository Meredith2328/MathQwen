#!/bin/bash
# Download Qwen2.5-72B-Instruct bnb-4bit (~38GB) to system disk via hf-mirror.
set -u
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=1
REPO=unsloth/Qwen2.5-72B-Instruct-bnb-4bit
DEST=/root/hf_cache/hub/models--unsloth--Qwen2.5-72B-Instruct-bnb-4bit/snapshots/main
mkdir -p "$DEST"
cd "$DEST"

echo "=== downloading $REPO -> $DEST ==="
/mnt/data/envs/ds/bin/python - "$REPO" <<'PY'
import os, subprocess, sys
from huggingface_hub import HfApi
repo = sys.argv[1]
api = HfApi(endpoint="https://hf-mirror.com")
files = api.list_repo_files(repo)
base = f"https://hf-mirror.com/{repo}/resolve/main/"
for f in files:
    if os.path.exists(f) and os.path.getsize(f) > 0:
        continue
    url = base + f
    print("downloading", f, flush=True)
    r = subprocess.run([
        "aria2c", "-x16", "-s16", "-k1M", "--max-tries=5", "--retry-wait=5",
        "--console-log-level=warn", "-o", f, url
    ])
    if r.returncode != 0:
        print("FAILED", f, flush=True)
        sys.exit(1)
print("ALL DONE", flush=True)
PY
echo "=== verify ==="
du -sh "$DEST"
ls -la "$DEST" | tail -6
