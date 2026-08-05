#!/bin/bash
for base in \
  "https://pypi.tuna.tsinghua.edu.cn/simple" \
  "https://mirrors.aliyun.com/pypi/simple" \
  "https://mirrors.huaweicloud.com/pypi/simple" \
  "https://mirrors.cloud.tencent.com/pypi/simple" ; do
  echo "== $base"
  url=$(curl -s -m 15 "$base/bitsandbytes/" | grep -o 'href="[^"]*cp310[^"]*manylinux[^"]*x86_64.whl"' | head -1 | sed 's/href="//;s/"$//')
  if [ -z "$url" ]; then echo "  (no cp310 wheel found)"; continue; fi
  case "$url" in
    http*) full="$url" ;;
    *) full="$base/$url" ;;
  esac
  curl -s -m 8 -o /dev/null -w "  rate %{speed_download}B/s bytes %{size_download} code %{http_code}\n" "$full"
done
