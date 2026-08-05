#!/bin/bash
# Evaluate a Megatron-LM GRPO checkpoint: custom export to HF + unified GSM8K eval.
set -e
export PATH=/mnt/data/envs/megatron/bin:/mnt/data/miniconda3/bin:$PATH
export VIRTUAL_ENV=/mnt/data/envs/megatron
export HF_HOME=/mnt/data/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
EXP=${1:-canonical}
CKPT=/mnt/data/projects/chap11/megatron/ckpt/$EXP
HF_OUT=/mnt/data/projects/chap11/megatron/hf_export/$EXP

echo "=== export $EXP $(date) ==="
mkdir -p /mnt/data/projects/chap11/megatron/hf_export
/mnt/data/envs/megatron/bin/python - "$CKPT" "$HF_OUT" <<'PY'
import sys
from functools import partial
from pathlib import Path
import torch
from megatron.bridge import AutoBridge
from megatron.bridge.training.model_load_save import temporary_distributed_context
from megatron.bridge.training.checkpointing import _load_model_weights_from_checkpoint

ckpt_root, out = sys.argv[1], sys.argv[2]
iters = [p for p in Path(ckpt_root).iterdir() if p.is_dir() and p.name.startswith("iter_")]
assert iters, f"no iter dirs in {ckpt_root}"
iter_dir = sorted(iters)[-1]
print("loading weights from", iter_dir)
bridge = AutoBridge.from_hf_pretrained("/mnt/data/models/Qwen3-0.6B")
provider = bridge.to_megatron_provider()
provider.tensor_model_parallel_size = 1
provider.pipeline_model_parallel_size = 1
provider.context_parallel_size = 1
provider.expert_model_parallel_size = 1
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

echo "=== eval $EXP ==="
/mnt/data/envs/megatron/bin/python /mnt/data/projects/chap11/common/gsm8k_eval.py \
  --model "$HF_OUT" --n "${EVAL_N:-500}" --max-new-tokens 512 \
  --out /mnt/data/projects/chap11/results/megatron/${EXP}_eval.json
echo "=== eval done $(date) ==="
