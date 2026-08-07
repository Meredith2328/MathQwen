#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step473_launch_balanced.sh \
  > /mnt/data/projects/chap11/logs/balanced_runner.log 2>&1 < /dev/null & echo $! > /tmp/bal_runner_pid'
sleep 5
echo "pid: $(cat /tmp/bal_runner_pid 2>/dev/null)"
