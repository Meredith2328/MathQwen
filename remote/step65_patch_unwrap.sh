#!/bin/bash
set -e
FILE=/mnt/data/projects/Megatron-Bridge/src/megatron/bridge/models/conversion/utils.py
/mnt/data/miniconda3/bin/python - "$FILE" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
old = "        module_instances = (DDP, torch_FSDP, megatron_FSDP, Float16Module, MegatronFSDP)"
new = "        module_instances = tuple(x for x in (DDP, torch_FSDP, megatron_FSDP, Float16Module, MegatronFSDP) if isinstance(x, type))  # patched: megatron-core main exposes FSDP factory fn"
assert old in s
open(p, "w").write(s.replace(old, new))
print("patched unwrap_model")
PY
bash /mnt/data/scripts/step58_convert.sh
