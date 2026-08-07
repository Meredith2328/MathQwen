#!/bin/bash
tar xzf /mnt/data/ds_env.tar.gz -C /mnt/data/envs/ds && echo EXTRACTED
/mnt/data/envs/ds/bin/python - <<'PY'
import torch, transformers, trl, peft, accelerate, datasets, wandb
print("torch", torch.__version__, "sm", torch.cuda.get_device_capability(), "cuda_avail", torch.cuda.is_available())
print("transformers", transformers.__version__, "trl", trl.__version__, "peft", peft.__version__)
PY
echo "=== ENV_VERIFY_DONE ==="
