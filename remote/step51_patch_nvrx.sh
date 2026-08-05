#!/bin/bash
set -e
FILE=/mnt/data/projects/Megatron-LM/megatron/core/dist_checkpointing/strategies/nvrx.py
python3 - "$FILE" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
old = 'nvrx_version = str(nvrx.__version__) if HAVE_NVRX else "0.0.0"'
new = 'nvrx_version = str(getattr(nvrx, "__version__", "0.0.0"))'
assert old in s, "pattern not found"
open(p, "w").write(s.replace(old, new))
print("patched", p)
PY
/mnt/data/envs/megatron/bin/python - <<'PY'
from megatron.bridge import AutoBridge
print("AutoBridge OK")
PY
