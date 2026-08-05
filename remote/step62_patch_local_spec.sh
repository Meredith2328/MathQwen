#!/bin/bash
set -e
FILE=/mnt/data/projects/Megatron-Bridge/src/megatron/bridge/models/gpt_provider.py
/mnt/data/miniconda3/bin/python - "$FILE" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
old = '''    if config.use_transformer_engine_full_layer_spec:
        return transformer_engine_full_layer_spec(config)
    else:
        return transformer_engine_layer_spec(config)'''
new = '''    if config.use_transformer_engine_full_layer_spec:
        return transformer_engine_full_layer_spec(config)
    else:
        try:
            return transformer_engine_layer_spec(config)
        except (ImportError, TypeError):
            return local_layer_spec(config)  # patched: fall back to local spec without TE'''
assert old in s
open(p, "w").write(s.replace(old, new))
print("patched default_layer_spec")
PY
bash /mnt/data/scripts/step58_convert.sh
