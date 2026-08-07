#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step455_run_ceiling_mixed.sh \
  > /mnt/data/projects/chap11/logs/ceiling_mixed.log 2>&1 < /dev/null & echo $! > /tmp/ceil_mix_pid'
sleep 5
echo "pid: $(cat /tmp/ceil_mix_pid 2>/dev/null)"
