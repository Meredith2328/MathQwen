#!/bin/bash
curl -s --max-time 60 "https://mirrors.aliyun.com/pytorch-wheels/cu128/" | grep -oE 'torch-2\.9\.[01][^"<]*cp310[^"<]*x86_64[^"<]*' | sort -u | head
echo '--- 2.8.x cp310 ---'
curl -s --max-time 60 "https://mirrors.aliyun.com/pytorch-wheels/cu128/" | grep -oE 'torch-2\.8\.[0-9][^"<]*cp310[^"<]*x86_64[^"<]*' | sort -u | head
