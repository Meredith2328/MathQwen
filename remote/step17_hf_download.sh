#!/bin/bash
set -e
echo "=== step17 HF downloads via hf-mirror $(date) ==="
export PATH=/mnt/data/miniconda3/bin:$PATH
/mnt/data/miniconda3/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple huggingface_hub datasets 2>&1 | tail -1
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HOME=/mnt/data/hf_cache
export HF_DATASETS_CACHE=/mnt/data/hf_datasets

if [ ! -f /mnt/data/models/Qwen3-0.6B/config.json ]; then
  echo "downloading Qwen3-0.6B ..."
  /mnt/data/miniconda3/bin/python - <<'PY'
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="Qwen/Qwen3-0.6B", local_dir="/mnt/data/models/Qwen3-0.6B")
print("model ->", p)
PY
fi

if [ ! -d /mnt/data/datasets/gsm8k ]; then
  echo "downloading GSM8K ..."
  /mnt/data/miniconda3/bin/python - <<'PY'
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_XET"] = "1"
from datasets import load_dataset
d = load_dataset("openai/gsm8k", "main")
d.save_to_disk("/mnt/data/datasets/gsm8k")
print("gsm8k saved:", {k: len(v) for k, v in d.items()})
PY
fi
echo "=== step17 done $(date) ==="
