#!/bin/bash
# Fast env installs for ha/ds using the Aliyun pytorch-wheels mirror (cu128).
set -u
export PATH=/mnt/data/miniconda3/bin:$PATH
export HF_HOME=/mnt/data/hf_cache
export HF_DATASETS_CACHE=/mnt/data/hf_datasets
TORCH_INDEX="https://mirrors.aliyun.com/pytorch-wheels/cu128"
PIP_MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"

exec > >(tee -a /mnt/data/logs/setup2.log) 2>&1
echo "=== step9 fast install $(date) ==="

(
  echo "[ds] installing torch (aliyun)..."
  /mnt/data/envs/ds/bin/pip install -i "$TORCH_INDEX" \
    --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple "torch==2.7.1" 2>&1 | tail -3
  echo "[ds] installing deps..."
  /mnt/data/envs/ds/bin/pip install $PIP_MIRROR \
    "accelerate>=1.0.0" "deepspeed>=0.16.0" "trl>=0.15.0" "transformers>=4.46.0" \
    "datasets>=2.20.0" "peft>=0.13.0" "bitsandbytes>=0.44.0" "wandb" "tensorboard" \
    "hf_transfer" "sentencepiece" "protobuf" 2>&1 | tail -3
  echo "[ds] install done"
) &

# wait for the pre-existing ha hello-agents install to finish, then ensure
# ha torch is the cu128 build (prevents CPU-torch from tuna PyPI).
(
  echo "[ha] waiting for running installs to settle..."
  while pgrep -f 'envs/ha/bin/python3.10 .*pip install' >/dev/null; do sleep 15; done
  echo "[ha] installing torch cu128 (aliyun)..."
  /mnt/data/envs/ha/bin/pip install -i "$TORCH_INDEX" \
    --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple "torch==2.7.1" 2>&1 | tail -3
  echo "[ha] torch ensured"
) &

wait
echo "=== step9 installs done $(date) ==="

# ---------- pre-download model & dataset (needs transformers/datasets) ----------
echo "=== pre-download Qwen3-0.6B + GSM8K ==="
/mnt/data/envs/ha/bin/python - <<'PY'
import os
os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_DATASETS_CACHE", "/mnt/data/hf_datasets")
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", trust_remote_code=True)
tok.save_pretrained("/mnt/data/models/Qwen3-0.6B")
try:
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", trust_remote_code=True)
    model.save_pretrained("/mnt/data/models/Qwen3-0.6B")
except Exception as e:
    print("model download failed:", e)
from datasets import load_dataset
d = load_dataset("openai/gsm8k", "main")
d.save_to_disk("/mnt/data/datasets/gsm8k")
print("done pre-download")
PY
echo "=== step9 fully done $(date) ==="
