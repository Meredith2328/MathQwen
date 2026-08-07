#!/bin/bash
set -u
mkdir -p /mnt/data/models
echo "=== scp Qwen3-0.6B from old box ==="
setsid bash -c 'nohup sshpass -p "${REMOTE_PASSWORD}" scp -r -o StrictHostKeyChecking=no ubuntu@36.103.177.241:/mnt/data/models/Qwen3-0.6B /mnt/data/models/ > /mnt/data/scp_model.log 2>&1 < /dev/null & echo $! > /tmp/scp3_pid'
sleep 5
echo "scp pid: $(cat /tmp/scp3_pid 2>/dev/null)"
while ps -p $(cat /tmp/scp3_pid 2>/dev/null) > /dev/null 2>&1; do sleep 10; done
du -sh /mnt/data/models/Qwen3-0.6B
ls /mnt/data/models/Qwen3-0.6B | head
echo "=== MODEL_OK ==="
