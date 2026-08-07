#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step467_run_ceiling_28.sh \
  > /mnt/data/projects/chap11/logs/ceiling_28.log 2>&1 < /dev/null & echo $! > /tmp/ceil28_pid'
sleep 5
echo "pid: $(cat /tmp/ceil28_pid 2>/dev/null)"
