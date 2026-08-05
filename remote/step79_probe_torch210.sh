#!/bin/bash
curl -s --max-time 60 "https://mirrors.aliyun.com/pytorch-wheels/cu130/" | grep -oE 'torch-2\.10\.[0-9][^"<]*cp312[^"<]*x86_64[^"<]*' | sort -u | head -8
echo '--- cu129 ---'
curl -s --max-time 60 "https://mirrors.aliyun.com/pytorch-wheels/cu129/" | grep -oE 'torch-2\.10\.[0-9][^"<]*cp312[^"<]*x86_64[^"<]*' | sort -u | head -8
