#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step458_launch_long_mixed.sh \
  > /mnt/data/projects/chap11/logs/long_mixed_runner.log 2>&1 < /dev/null & echo $! > /tmp/lm_runner_pid'
sleep 5
echo "pid: $(cat /tmp/lm_runner_pid 2>/dev/null)"
