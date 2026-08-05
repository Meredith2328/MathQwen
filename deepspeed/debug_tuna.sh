#!/bin/bash
echo "=== content of filelock wheel file ==="
cat /mnt/data/wheels/filelock-3.32.2-py3-none-any.whl
echo
echo "=== tuna filelock first href ==="
url=$(curl -s -m 30 "https://pypi.tuna.tsinghua.edu.cn/simple/filelock/" | grep -oE 'href="[^"]+\.whl"' | head -1 | sed 's/href="//;s/"$//')
echo "$url"
echo "=== download with -L ==="
curl -sL -m 30 -o /tmp/fl.whl -w 'rate %{speed_download}B/s bytes %{size_download} code %{http_code}\n' "$url"
ls -la /tmp/fl.whl
