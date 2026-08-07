#!/bin/bash
set -eu
SP=/mnt/data/envs/ds/lib/python3.10/site-packages
# safety: must be exactly this env's site-packages
case "$SP" in
  /mnt/data/envs/ds/*) ;;
  *) echo "refusing"; exit 1 ;;
esac
rm -rf "$SP"
mkdir -p "$SP"
tar xzf /mnt/data/ds_env.tar.gz -C /mnt/data/envs/ds
echo EXTRACTED
/mnt/data/envs/ds/bin/python - <<'PY'
import torch, transformers, trl, peft, accelerate, datasets, wandb
print("torch", torch.__version__, "sm", torch.cuda.get_device_capability(), "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__, "trl", trl.__version__, "peft", peft.__version__)
PY
echo "=== ENV_OK ==="
