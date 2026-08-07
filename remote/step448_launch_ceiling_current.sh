#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step447_run_ceiling_current.sh \
  > /mnt/data/projects/chap11/logs/ceiling_current.log 2>&1 < /dev/null & echo $! > /tmp/ceil_cur_pid'
sleep 5
echo "pid: $(cat /tmp/ceil_cur_pid 2>/dev/null)"
