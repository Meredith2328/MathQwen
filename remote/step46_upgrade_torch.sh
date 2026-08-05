#!/bin/bash
set -u
echo "=== step46 upgrade torch 2.9.0 $(date) ==="
W="/mnt/data/wheels/torch-2.9.0+cu128-cp310-cp310-manylinux_2_28_x86_64.whl"
MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"
(
  echo "[ds] upgrade..."
  /mnt/data/envs/ds/bin/pip install $MIRROR --force-reinstall "$W" 2>&1 | tail -2
  /mnt/data/envs/ds/bin/python -c 'import torch; print("ds", torch.__version__, torch.cuda.is_available())'
) &
(
  echo "[ha] upgrade..."
  /mnt/data/envs/ha/bin/pip install $MIRROR --force-reinstall "$W" 2>&1 | tail -2
  /mnt/data/envs/ha/bin/python -c 'import torch; print("ha", torch.__version__, torch.cuda.is_available())'
) &
wait
echo "=== step46 done $(date) ==="
