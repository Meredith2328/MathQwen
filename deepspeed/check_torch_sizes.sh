#!/bin/bash
INDEX="https://mirrors.aliyun.com/pytorch-wheels/cu128"
for w in \
  "torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" \
  "torch-2.7.1-cp310-cp310-manylinux_2_28_x86_64.whl" ; do
  echo "== $w"
  curl -sI -m 20 "$INDEX/$w" | grep -iE 'HTTP|content-length'
done
