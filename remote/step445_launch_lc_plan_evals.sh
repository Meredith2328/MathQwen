#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step444_run_lc_plan_evals.sh \
  > /mnt/data/projects/chap11/logs/lc_plan_evals.log 2>&1 < /dev/null & echo $! > /tmp/lc_plan_pid'
sleep 5
echo "pid: $(cat /tmp/lc_plan_pid 2>/dev/null)"
