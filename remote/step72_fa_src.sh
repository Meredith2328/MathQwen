#!/bin/bash
set -e
cd /mnt/data/wheels
URL="https://files.pythonhosted.org/packages/3b/b2/8d76c41ad7974ee264754709c22963447f7f8134613fd9ce80984ed0dab7/flash_attn-2.8.3.tar.gz"
for i in 1 2 3 4 5; do
  curl -L -C - --retry 3 --max-time 300 -o flash_attn-2.8.3.tar.gz "$URL"
  sz=$(stat -c%s flash_attn-2.8.3.tar.gz)
  if [ "$sz" -gt 7000000 ]; then break; fi
done
tar -xzf flash_attn-2.8.3.tar.gz -C /mnt/data/wheels
/mnt/data/miniconda3/bin/python - <<'PY'
import re
s = open("/mnt/data/wheels/flash_attn-2.8.3/setup.py").read()
m = re.search(r"supported_arches\s*=\s*\[[^\]]*\]", s, re.S)
print(m.group(0)[:700] if m else "not found")
for line in s.splitlines():
    if "sm120" in line.lower() or "12.0" in line:
        print("HIT:", line)
PY
