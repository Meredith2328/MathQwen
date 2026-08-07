#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step477_run_ceiling_balanced_hint.sh \
  > /mnt/data/projects/chap11/logs/ceiling_balanced_hint.log 2>&1 < /dev/null & echo $! > /tmp/ceil_bh_pid'
sleep 5
echo "pid: $(cat /tmp/ceil_bh_pid 2>/dev/null)"
