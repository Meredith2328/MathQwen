#!/bin/bash
curl -s --max-time 20 "https://mirrors.aliyun.com/pytorch-wheels/cu128/" | grep -oE '(torchvision|torchaudio)-[0-9]+\.[0-9]+\.[0-9]+[^"<]*cp310[^"<]*x86_64\.whl' | sort -u | tail -10
