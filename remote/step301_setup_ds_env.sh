#!/bin/bash
# Stage 2: create ds env (Python 3.10) + install torch cu128 + TRL/DS stack.
set -eu
export PATH=/mnt/data/miniconda3/bin:$PATH

cat > /home/ubuntu/.condarc <<'EOF'
channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free
default_channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
custom_channels:
  conda-forge: https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
channel_priority: flexible
EOF

if [ ! -x /mnt/data/envs/ds/bin/python ]; then
  conda create -p /mnt/data/envs/ds python=3.10 -y
fi

P=/mnt/data/envs/ds/bin/python
$P -m pip install -q --upgrade pip

echo "=== install torch cu128 (aliyun) ==="
$P -m pip install -q torch==2.10.0+cu128 torchvision==0.25.0+cu128 torchaudio==2.10.0+cu128 \
  --index-url https://mirrors.aliyun.com/pytorch-wheels/cu128/

$P -c "import torch; assert torch.cuda.is_available(); print('torch ok', torch.__version__, torch.cuda.get_device_capability())"

echo "=== install deps (tsinghua) ==="
$P -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "transformers==5.14.1" "trl==1.9.2" "peft==0.20.0" "accelerate==1.14.0" \
  "datasets==5.0.1" "bitsandbytes==0.50.0" "deepspeed==0.19.3" "wandb==0.28.1" \
  "numpy==2.2.6" "tokenizers==0.22.2" "safetensors==0.8.0" \
  "sentencepiece" "einops" "typing_extensions"

echo "=== verify ==="
$P -c "import torch, transformers, trl, peft, accelerate, datasets, bitsandbytes, deepspeed, wandb; print('torch', torch.__version__, '| sm', torch.cuda.get_device_capability()); print('transformers', transformers.__version__, 'trl', trl.__version__, 'peft', peft.__version__, 'ds', deepspeed.__version__)"
echo "=== DS_ENV_READY ==="
