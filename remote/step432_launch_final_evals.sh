#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step429_run_final_evals.sh \
  > /mnt/data/projects/chap11/logs/final_evals.log 2>&1 < /dev/null & echo $! > /tmp/final_evals_pid'
sleep 5
echo "pid: $(cat /tmp/final_evals_pid 2>/dev/null)"
