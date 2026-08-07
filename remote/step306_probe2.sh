#!/bin/bash
echo "=== aliyun cu128 torch x86_64 versions ==="
curl -s --max-time 20 "https://mirrors.aliyun.com/pytorch-wheels/cu128/" | grep -oE 'torch-[0-9]+\.[0-9]+\.[0-9]+[^"<]*x86_64\.whl' | sort -u | head -20
echo "=== tuna cu128 (raw) ==="
curl -s --max-time 20 "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu128/" | head -c 800
echo
echo "=== tuna torch 2.9 x86_64 ==="
curl -s --max-time 20 "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu128/" | grep -oE 'torch-2\.9[^"<]*x86_64\.whl' | head -5
