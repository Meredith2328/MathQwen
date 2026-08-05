#!/bin/bash
# Download Qwen2.5-72B-Instruct-bnb-4bit via ModelScope (CN CDN) to system disk.
set -u
cd /mnt/data/scripts
setsid bash -c 'nohup /mnt/data/envs/ds/bin/modelscope download --model unsloth/Qwen2.5-72B-Instruct-bnb-4bit --local_dir /home/ubuntu/ms_models/Qwen2.5-72B-Instruct-bnb-4bit > /mnt/data/logs/dl_ms.log 2>&1 < /dev/null & echo $! > /tmp/dlms_pid'
sleep 5
echo "pid: $(cat /tmp/dlms_pid 2>/dev/null)"
ps -p $(cat /tmp/dlms_pid 2>/dev/null) -o pid,stat,etime 2>/dev/null | tail -1
