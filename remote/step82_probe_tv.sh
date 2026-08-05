#!/bin/bash
curl -s --max-time 60 "https://mirrors.aliyun.com/pytorch-wheels/cu130/" | grep -oE 'torchvision-0\.2[0-9]\.[0-9][^"<]*cp312[^"<]*x86_64[^"<]*' | sort -u | head -10
