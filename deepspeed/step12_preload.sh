#!/bin/bash
# Pre-download Qwen3-0.6B + GSM8K via hf-mirror (HF hub is blocked from this host).
set -u
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/mnt/data/hf_cache
export HF_DATASETS_CACHE=/mnt/data/hf_datasets
echo "=== step12 preload $(date) ==="
/mnt/data/envs/ds/bin/python - <<'PY'
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_DATASETS_CACHE", "/mnt/data/hf_datasets")
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", trust_remote_code=True)
tok.save_pretrained("/mnt/data/models/Qwen3-0.6B")
try:
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", trust_remote_code=True)
    model.save_pretrained("/mnt/data/models/Qwen3-0.6B")
except Exception as e:
    print("model download failed:", repr(e))
from datasets import load_dataset
d = load_dataset("openai/gsm8k", "main")
d.save_to_disk("/mnt/data/datasets/gsm8k")
print("done preload")
PY
echo "=== step12 done $(date) ==="
