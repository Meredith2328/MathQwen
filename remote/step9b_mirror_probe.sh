#!/bin/bash
echo '=== pip procs full ==='
ps aux | grep -E 'pip install' | grep -v grep
echo '=== TUNA cu128 index ==='
curl -s --max-time 20 "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu128/" | grep -oE 'torch-2\.7\.1[^"<]*' | head -8
echo '=== ALIYUN cu128 index ==='
curl -s --max-time 20 "https://mirrors.aliyun.com/pytorch-wheels/cu128/" | grep -oE 'torch-2\.7\.1[^"<]*' | head -8
echo '=== SJTU cu128 index ==='
curl -s --max-time 20 "https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/" | grep -oE 'torch-2\.7\.1[^"<]*' | head -8
echo '=== TENCENT cu128 index ==='
curl -s --max-time 20 "https://mirrors.cloud.tencent.com/pytorch-wheels/cu128/" | grep -oE 'torch-2\.7\.1[^"<]*' | head -8
