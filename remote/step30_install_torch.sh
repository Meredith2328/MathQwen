#!/bin/bash
set -u
echo "=== step30 install torch all envs $(date) ==="
MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"

(
  echo "[ha] installing torch..."
  /mnt/data/envs/ha/bin/pip install $MIRROR "/mnt/data/wheels/torch-2.7.1+cu128-cp310-cp310-manylinux_2_28_x86_64.whl" 2>&1 | tail -2
  /mnt/data/envs/ha/bin/python -c 'import torch; print("[ha]", torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())'
) &
(
  echo "[ds] installing torch..."
  /mnt/data/envs/ds/bin/pip install $MIRROR "/mnt/data/wheels/torch-2.7.1+cu128-cp310-cp310-manylinux_2_28_x86_64.whl" 2>&1 | tail -2
  /mnt/data/envs/ds/bin/python -c 'import torch; print("[ds]", torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())'
) &
(
  echo "[megatron] installing torch..."
  /mnt/data/envs/megatron/bin/pip install $MIRROR "/mnt/data/wheels/torch-2.9.0+cu128-cp312-cp312-manylinux_2_28_x86_64.whl" 2>&1 | tail -2
  /mnt/data/envs/megatron/bin/python -c 'import torch; print("[megatron]", torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())'
) &
(
  echo "[verl] installing torch..."
  /mnt/data/envs/verl/bin/pip install $MIRROR "/mnt/data/wheels/torch-2.9.0+cu128-cp312-cp312-manylinux_2_28_x86_64.whl" 2>&1 | tail -2
  /mnt/data/envs/verl/bin/python -c 'import torch; print("[verl]", torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())'
) &
wait
echo "=== step30 done $(date) ==="
