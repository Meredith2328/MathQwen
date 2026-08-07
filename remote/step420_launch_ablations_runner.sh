#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step419_launch_ablations.sh \
  > /mnt/data/projects/chap11/logs/ablations.log 2>&1 < /dev/null & echo $! > /tmp/ablations_pid'
sleep 5
echo "pid: $(cat /tmp/ablations_pid 2>/dev/null)"
