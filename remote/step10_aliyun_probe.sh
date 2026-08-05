#!/bin/bash
echo '=== torch 2.7.1 cp310 ==='
curl -s --max-time 20 "https://mirrors.aliyun.com/pytorch-wheels/cu128/" | grep -oE 'torch-2\.7\.1[^"<]*cp310[^"<]*x86_64[^"<]*' | sort -u | head
echo '=== torch 2.7.1 cp311 ==='
curl -s --max-time 20 "https://mirrors.aliyun.com/pytorch-wheels/cu128/" | grep -oE 'torch-2\.7\.1[^"<]*cp311[^"<]*x86_64[^"<]*' | sort -u | head
echo '=== torch 2.9.0 cp311 ==='
curl -s --max-time 20 "https://mirrors.aliyun.com/pytorch-wheels/cu128/" | grep -oE 'torch-2\.9\.0[^"<]*cp311[^"<]*x86_64[^"<]*' | sort -u | head
echo '=== torch 2.9.0 cp312 ==='
curl -s --max-time 20 "https://mirrors.aliyun.com/pytorch-wheels/cu128/" | grep -oE 'torch-2\.9\.0[^"<]*cp312[^"<]*x86_64[^"<]*' | sort -u | head
echo '=== current envs pip torch state ==='
for e in ha ds megatron; do
  echo "-- $e --"
  /mnt/data/envs/$e/bin/pip show torch 2>/dev/null | grep -E '^(Name|Version)' || echo 'torch missing'
done
