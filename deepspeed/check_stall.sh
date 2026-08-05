#!/bin/bash
echo "== curl aliyun 25s sustained =="
curl -s -m 25 -o /dev/null -w 'rate %{speed_download}B/s bytes %{size_download}\n' \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl"
