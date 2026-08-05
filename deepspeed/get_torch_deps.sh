#!/bin/bash
set -u
INDEX="https://mirrors.aliyun.com/pytorch-wheels/cu128"
curl -s -m 60 "$INDEX/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl.metadata" -o /tmp/torch.metadata
echo "metadata bytes: $(stat -c %s /tmp/torch.metadata 2>/dev/null)"
grep -E '^(Name|Version|Requires-Dist):' /tmp/torch.metadata
