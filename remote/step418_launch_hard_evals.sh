#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step417_run_hard_evals.sh \
  > /mnt/data/projects/chap11/logs/hard_evals.log 2>&1 < /dev/null & echo $! > /tmp/hard_evals_pid'
sleep 5
echo "pid: $(cat /tmp/hard_evals_pid 2>/dev/null)"
