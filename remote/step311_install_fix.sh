#!/bin/bash
set -eu
cd /mnt/data/wheels
for f in *%2B*; do
  mv "$f" "${f//%2B/+}"
done
ls -la
/mnt/data/envs/ds/bin/python -m pip install -q --no-deps torch-*.whl torchvision-*.whl
/mnt/data/envs/ds/bin/python - <<'PY'
import torch, torchvision
print("torch", torch.__version__, "tv", torchvision.__version__)
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_capability())
PY
echo "=== TORCH_OK ==="
