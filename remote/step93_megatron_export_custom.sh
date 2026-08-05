#!/bin/bash
set -e
export PATH=/mnt/data/envs/megatron/bin:/mnt/data/miniconda3/bin:$PATH
export VIRTUAL_ENV=/mnt/data/envs/megatron
export HF_HOME=/mnt/data/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
EXP=${1:-smoke}
CKPT=/mnt/data/projects/chap11/megatron/ckpt/$EXP
HF_OUT=/mnt/data/projects/chap11/megatron/hf_export/$EXP
echo "=== custom export $EXP $(date) ==="
mkdir -p /mnt/data/projects/chap11/megatron/hf_export
/mnt/data/envs/megatron/bin/python - "$CKPT" "$HF_OUT" <<'PY'
import sys
from pathlib import Path
from megatron.bridge import AutoBridge
from megatron.bridge.training.model_load_save import temporary_distributed_context
from megatron.bridge.training.checkpointing import _load_model_weights_from_checkpoint

ckpt_root, out = sys.argv[1], sys.argv[2]
iter_dir = sorted([p for p in Path(ckpt_root).iterdir() if p.is_dir() and p.name.startswith("iter_")])[-1]
print("loading weights from", iter_dir)

bridge = AutoBridge.from_hf_pretrained("/mnt/data/models/Qwen3-0.6B")
provider = bridge.to_megatron_provider()
provider.tensor_model_parallel_size = 1
provider.pipeline_model_parallel_size = 1
provider.context_parallel_size = 1
provider.expert_model_parallel_size = 1
from functools import partial
import torch
provider.init_method = partial(torch.nn.init.normal_, mean=0.0, std=0.02)
provider.output_layer_init_method = partial(torch.nn.init.normal_, mean=0.0, std=0.02)
provider.sequence_parallel = False
provider.params_dtype = torch.bfloat16

with temporary_distributed_context(backend="gloo"):
    model = provider.provide_distributed_model(wrap_with_ddp=False, use_cpu_initialization=True)
    _load_model_weights_from_checkpoint(str(iter_dir), model)
    bridge.save_hf_pretrained(model, out, show_progress=True)
print("saved HF model ->", out)
PY
echo "=== export done $(date) ==="
