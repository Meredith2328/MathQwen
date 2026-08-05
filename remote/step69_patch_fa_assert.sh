#!/bin/bash
set -e
FILE=/mnt/data/projects/Megatron-LM/megatron/core/transformer/attention.py
/mnt/data/miniconda3/bin/python - "$FILE" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
old = """        if inference_context and inference_context.is_dynamic_batching():
            assert (
                HAVE_FA4 or HAVE_FA3 or is_fa_min_version("2.7.3")
            ), "flash attn verion v2.7.3 and above is required for dynamic batching."
"""
new = """        if inference_context and inference_context.is_dynamic_batching():
            if self.config.attention_backend == AttnBackend.flash:
                assert (
                    HAVE_FA4 or HAVE_FA3 or is_fa_min_version("2.7.3")
                ), "flash attn verion v2.7.3 and above is required for dynamic batching."
"""
assert old in s, "pattern not found"
open(p, "w").write(s.replace(old, new))
print("patched attention.py assert")
PY
bash /mnt/data/scripts/step68_megatron_smoke.sh
