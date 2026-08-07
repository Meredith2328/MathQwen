#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step464_launch_train28.sh \
  > /mnt/data/projects/chap11/logs/train28_runner.log 2>&1 < /dev/null & echo $! > /tmp/t28_pid'
sleep 5
echo "pid: $(cat /tmp/t28_pid 2>/dev/null)"
