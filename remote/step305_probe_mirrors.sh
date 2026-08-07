#!/bin/bash
which aria2c wget curl 2>/dev/null
for m in mirrors.tuna.tsinghua.edu.cn/pytorch-wheels mirrors.aliyun.com/pytorch-wheels mirror.sjtu.edu.cn/pytorch-wheels mirrors.cloud.tencent.com/pytorch-wheels; do
  echo "== $m =="
  curl -s --max-time 15 "https://$m/cu128/" | grep -oE 'torch-2\.9\.0[^"<]*cp310[^"<]*\.whl' | head -2
done
