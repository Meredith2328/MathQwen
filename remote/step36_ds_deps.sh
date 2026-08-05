#!/bin/bash
set -u
echo "=== step36 ds deps $(date) ==="
/mnt/data/envs/ds/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "accelerate>=1.0.0" "deepspeed>=0.16.0" "trl>=0.15.0" "transformers>=4.46.0" \
  "datasets>=2.20.0" "peft>=0.13.0" "bitsandbytes>=0.44.0" "wandb" "tensorboard" \
  "hf_transfer" "sentencepiece" "protobuf" 2>&1 | tail -3
echo "rc=$?"
/mnt/data/envs/ds/bin/python - <<'PY'
import trl, transformers, accelerate, deepspeed, peft, torch
print("ds deps OK", trl.__version__, transformers.__version__, deepspeed.__version__)
PY
echo "=== step36 done $(date) ==="
