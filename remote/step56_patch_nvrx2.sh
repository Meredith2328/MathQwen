#!/bin/bash
set -e
FILE=/mnt/data/projects/Megatron-LM/megatron/core/dist_checkpointing/strategies/nvrx.py
/mnt/data/miniconda3/bin/python - "$FILE" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
old = "    return PkgVersion(nvrx_version) >= PkgVersion(version)"
new = "    return True  # patched: NVRx 0.6.0 needs glibc 2.39 (Ubuntu 24.04+); we do not use NVRx async ckpt"
assert old in s
open(p, "w").write(s.replace(old, new))
print("patched")
PY
/mnt/data/envs/megatron/bin/python - <<'PY'
from megatron.bridge import AutoBridge
print("AutoBridge OK")
PY
