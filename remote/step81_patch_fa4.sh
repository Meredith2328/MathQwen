#!/bin/bash
set -e
FILE=/mnt/data/projects/Megatron-LM/megatron/core/transformer/attention.py
/mnt/data/miniconda3/bin/python - "$FILE" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
old = """    try:
        HAVE_FA4 = _Version(_get_dist_version("flash-attn-4")) >= _Version(_MIN_FA4_VERSION)
    except PackageNotFoundError:
        HAVE_FA4 = False
except ImportError:
    HAVE_FA4 = False"""
new = """    try:
        HAVE_FA4 = _Version(_get_dist_version("flash-attn-4")) >= _Version(_MIN_FA4_VERSION)
    except PackageNotFoundError:
        HAVE_FA4 = False
except Exception:
    HAVE_FA4 = False  # patched: tolerate AttributeError from cutlass/cute mismatch when FA4 absent"""
assert old in s
open(p, "w").write(s.replace(old, new))
print("patched FA4 import guard")
PY
bash /mnt/data/scripts/step68_megatron_smoke.sh
