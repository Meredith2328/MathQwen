#!/bin/bash
/mnt/data/envs/megatron/bin/python - <<'PY'
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import TorchFullyShardedDataParallel as torch_FSDP
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel as megatron_FSDP
from megatron.core.distributed.fsdp.src.megatron_fsdp.megatron_fsdp import MegatronFSDP
from megatron.core.transformer.module import Float16Module
for name, cls in [("DDP", DDP), ("torch_FSDP", torch_FSDP), ("megatron_FSDP", megatron_FSDP),
                  ("MegatronFSDP", MegatronFSDP), ("Float16Module", Float16Module)]:
    print(name, "->", cls)
PY
