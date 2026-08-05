#!/bin/bash
set -e
cd /mnt/data/wheels
URL=$(curl -s --max-time 60 "https://pypi.tuna.tsinghua.edu.cn/simple/flash-attn/" | grep -oE 'href="[^"]*flash_attn-2\.8\.3\.tar\.gz[^"]*"' | head -1 | sed 's/href="//;s/"$//')
case "$URL" in
  ../../*) URL="https://pypi.tuna.tsinghua.edu.cn/${URL#../../}" ;;
  /packages/*) URL="https://pypi.tuna.tsinghua.edu.cn$URL" ;;
esac
echo "URL: $URL"
curl -L -s --retry 3 --max-time 300 -o flash_attn-2.8.3.tar.gz "$URL"
ls -la flash_attn-2.8.3.tar.gz
tar -xzf flash_attn-2.8.3.tar.gz -C /mnt/data/wheels
/mnt/data/miniconda3/bin/python - <<'PY'
import re
s = open("/mnt/data/wheels/flash_attn-2.8.3/setup.py").read()
m = re.search(r"supported_arches\s*=\s*\[[^\]]*\]", s, re.S)
print("ARCHES:", m.group(0)[:600] if m else "none")
for line in s.splitlines():
    if "sm120" in line.lower() or "12.0" in line:
        print("HIT:", line.strip())
PY
