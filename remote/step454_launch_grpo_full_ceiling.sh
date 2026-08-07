#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step453_run_grpo_full_ceiling.sh \
  > /mnt/data/projects/chap11/logs/grpo_full_ceil.log 2>&1 < /dev/null & echo $! > /tmp/grpo_fc_pid'
sleep 5
echo "pid: $(cat /tmp/grpo_fc_pid 2>/dev/null)"
