#!/bin/bash
URL="transformers/transformers-5.14.1-py3-none-any.whl"
for m in \
  "https://mirrors.cloud.tencent.com/pypi/simple" \
  "https://mirror.sjtu.edu.cn/pypi/web/simple" \
  "https://mirror.baidu.com/pypi/simple" \
  "https://pypi.tuna.tsinghua.edu.cn/simple" \
  "https://mirrors.aliyun.com/pypi/simple" ; do
  echo -n "$m : "
  timeout 30 curl -s -o /dev/null -w '%{speed_download} B/s\n' -L "$m/$URL"
done
