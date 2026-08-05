#!/bin/bash
set -u
export PATH=/mnt/data/miniconda3/bin:$PATH
echo "=== step10 ds torch $(date) ==="
/mnt/data/envs/ds/bin/pip install --timeout 60 --retries 20 \
  -i https://mirrors.aliyun.com/pytorch-wheels/cu128 \
  --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  "torch==2.7.1" 2>&1 | tee /mnt/data/logs/ds_torch_install.log | tail -5
echo "=== step10 done $(date) rc=$? ==="
