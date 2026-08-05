#!/bin/bash
set -e
cd /mnt/data/wheels
/mnt/data/envs/megatron/bin/pip download --no-deps --no-binary :all: "flash-attn==2.8.3" -d /mnt/data/wheels 2>&1 | tail -2
ls -la /mnt/data/wheels/flash_attn-2.8.3.tar.gz
tar -xzf flash_attn-2.8.3.tar.gz -C /mnt/data/wheels
grep -n "supported_arches" /mnt/data/wheels/flash_attn-2.8.3/setup.py | head -3
python3 - <<'PY'
import re
s = open("/mnt/data/wheels/flash_attn-2.8.3/setup.py").read()
m = re.search(r"supported_arches\s*=\s*\[[^\]]*\]", s, re.S)
print(m.group(0)[:600] if m else "not found")
PY
