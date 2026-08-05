#!/bin/bash
URLS=(
  "https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp310-cp310-linux_x86_64.whl"
  "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-linux_x86_64.whl"
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-linux_x86_64.whl"
  "https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-linux_x86_64.whl"
)
for u in "${URLS[@]}"; do
  echo "== $u"
  curl -sI --max-time 20 "$u" | grep -iE 'HTTP|content-length|location' | head -4
done
echo '=== current pip procs ==='
ps aux | grep -E 'pip install' | grep -v grep | awk '{print $2, $13, $14, $15}' | head
echo '=== pip cache usage ==='
du -sh ~/.cache/pip 2>/dev/null || echo none
