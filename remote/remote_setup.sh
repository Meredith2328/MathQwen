#!/bin/bash
# One-time remote setup: miniconda + per-framework conda envs + HF caches.
# Run as: bash remote_setup.sh  (background via nohup)
set -u

export HF_HOME=/mnt/data/hf_cache
export HF_DATASETS_CACHE=/mnt/data/hf_datasets
mkdir -p /mnt/data/{logs,hf_cache,hf_datasets,envs,projects,scripts,locks}
exec > >(tee -a /mnt/data/logs/setup.log) 2>&1

echo "=== setup start $(date) ==="

# ---------- Miniconda ----------
if [ ! -x /mnt/data/miniconda3/bin/conda ]; then
  echo "installing miniconda..."
  wget -q https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p /mnt/data/miniconda3
fi
export PATH=/mnt/data/miniconda3/bin:$PATH
conda config --set channel_priority flexible || true

PIP_MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"

# ---------- env creation (parallel) ----------
echo "creating env ha..."
if [ ! -x /mnt/data/envs/ha/bin/python ]; then
  conda create -y -p /mnt/data/envs/ha python=3.10 --override-channels -c conda-forge 2>&1 | tail -2
else
  echo "env ha already exists"
fi

echo "creating env ds..."
if [ ! -x /mnt/data/envs/ds/bin/python ]; then
  conda create -y -p /mnt/data/envs/ds python=3.10 --override-channels -c conda-forge 2>&1 | tail -2
else
  echo "env ds already exists"
fi

echo "envs created:"
ls -d /mnt/data/envs/*/bin/python 2>/dev/null || true

# ---------- installs in parallel ----------
(
  echo "[ha] installing torch..."
  /mnt/data/envs/ha/bin/pip install $PIP_MIRROR "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -2
  echo "[ha] installing hello-agents..."
  /mnt/data/envs/ha/bin/pip install $PIP_MIRROR "hello-agents[rl]==0.2.5" 2>&1 | tail -2
  echo "[ha] install done"
) &
(
  echo "[ds] installing torch..."
  /mnt/data/envs/ds/bin/pip install $PIP_MIRROR "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -2
  echo "[ds] installing deps..."
  /mnt/data/envs/ds/bin/pip install $PIP_MIRROR \
    "accelerate>=1.0.0" "deepspeed>=0.16.0" "trl>=0.15.0" "transformers>=4.46.0" \
    "datasets>=2.20.0" "peft>=0.13.0" "bitsandbytes>=0.44.0" "wandb" "tensorboard" \
    "hf_transfer" "sentencepiece" "protobuf" 2>&1 | tail -2
  echo "[ds] install done"
) &
wait
echo "both envs ready"

# ---------- pre-download model & dataset ----------
/mnt/data/envs/ha/bin/python - <<'PY'
import os
os.environ.setdefault("HF_HOME", "/mnt/data/hf_cache")
os.environ.setdefault("HF_DATASETS_CACHE", "/mnt/data/hf_datasets")
print("downloading Qwen3-0.6B and GSM8K ...")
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

echo "=== setup done $(date) ==="
