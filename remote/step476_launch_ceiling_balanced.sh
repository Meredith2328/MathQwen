#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step475_run_ceiling_balanced.sh \
  > /mnt/data/projects/chap11/logs/ceiling_balanced.log 2>&1 < /dev/null & echo $! > /tmp/ceil_bal_pid'
sleep 5
echo "pid: $(cat /tmp/ceil_bal_pid 2>/dev/null)"
