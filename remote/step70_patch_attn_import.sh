#!/bin/bash
set -e
FILE=/mnt/data/projects/Megatron-LM/megatron/core/transformer/attention.py
/mnt/data/miniconda3/bin/python - "$FILE" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
s = s.replace("from .enums import AttnMaskType", "from .enums import AttnBackend, AttnMaskType")
open(p, "w").write(s)
print("patched import")
PY
bash /mnt/data/scripts/step68_megatron_smoke.sh
