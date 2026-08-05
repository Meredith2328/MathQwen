#!/bin/bash
set -e
echo "=== step12 megatron bridge + convert $(date) ==="
export PATH=/mnt/data/miniconda3/bin:$PATH
export HF_HOME=/mnt/data/hf_cache
export HF_DATASETS_CACHE=/mnt/data/hf_datasets
export VIRTUAL_ENV=/mnt/data/envs/megatron
MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"
PIP=/mnt/data/envs/megatron/bin/pip
PY=/mnt/data/envs/megatron/bin/python

# populate bridge's megatron-core submodule
if [ ! -d /mnt/data/projects/Megatron-Bridge/3rdparty/Megatron-LM/megatron ]; then
  mkdir -p /mnt/data/projects/Megatron-Bridge/3rdparty
  cp -r /mnt/data/projects/Megatron-LM /mnt/data/projects/Megatron-Bridge/3rdparty/Megatron-LM
  echo "3rdparty/Megatron-LM populated"
fi

$PIP install $MIRROR -e /mnt/data/projects/Megatron-Bridge 2>&1 | tail -4
$PIP install $MIRROR "nemo-run==0.10.0" flask-restful uvloop datasets evaluate einops sentencepiece uv "numpy<3" 2>&1 | tail -3

echo "--- verify bridge ---"
cd /mnt/data/projects/Megatron-Bridge
$PY - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_capability())
from megatron.bridge import AutoBridge
print("AutoBridge OK")
PY

# download base model if missing
if [ ! -f /mnt/data/models/Qwen3-0.6B/config.json ]; then
  echo "--- download Qwen3-0.6B ---"
  $PY - <<'PY'
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", trust_remote_code=True)
tok.save_pretrained("/mnt/data/models/Qwen3-0.6B")
model.save_pretrained("/mnt/data/models/Qwen3-0.6B")
print("saved to /mnt/data/models/Qwen3-0.6B")
PY
fi

echo "--- convert HF -> Megatron ---"
mkdir -p /mnt/data/projects/chap11/megatron/ckpt
cd /mnt/data/projects/Megatron-Bridge
bash scripts/conversion/convert.sh import \
  --hf-model /mnt/data/models/Qwen3-0.6B \
  --megatron-path /mnt/data/projects/chap11/megatron/ckpt/qwen3_0_6b_mcore 2>&1 | tail -20

echo "--- converted ckpt ---"
ls -R /mnt/data/projects/chap11/megatron/ckpt/qwen3_0_6b_mcore | head -40
echo "=== step12 done $(date) ==="
