#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step434_rerun_mt_evals.sh \
  > /mnt/data/projects/chap11/logs/mt_rerun.log 2>&1 < /dev/null & echo $! > /tmp/mt_rerun_pid'
sleep 5
echo "pid: $(cat /tmp/mt_rerun_pid 2>/dev/null)"
