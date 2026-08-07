#!/bin/bash
# Download torch 2.10.0+cu128 wheels from aliyun mirror and install locally.
set -eu
mkdir -p /mnt/data/wheels
cd /mnt/data/wheels

M="https://mirrors.aliyun.com/pytorch-wheels/cu128"
WHEELS=(
  "torch-2.10.0%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl"
  "torchvision-0.25.0%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl"
)
for w in "${WHEELS[@]}"; do
  if [ ! -s "$w" ]; then
    echo "downloading $w"
    wget -q -c --tries=8 --timeout=60 "$M/$w" -O "$w" || curl -L --retry 8 -C - -o "$w" "$M/$w"
  fi
  ls -la "$w"
done

/mnt/data/envs/ds/bin/python -m pip install -q --no-deps /mnt/data/wheels/*.whl
/mnt/data/envs/ds/bin/python -c "import torch, torchvision; print('torch', torch.__version__, 'tv', torchvision.__version__); print('cuda avail:', torch.cuda.is_available(), 'sm:', torch.cuda.get_device_capability())"
echo "=== TORCH_WHEELS_OK ==="
