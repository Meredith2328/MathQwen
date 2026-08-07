#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step471_run_hint_probe.sh \
  > /mnt/data/projects/chap11/logs/hint_probe.log 2>&1 < /dev/null & echo $! > /tmp/hint_pid'
sleep 5
echo "pid: $(cat /tmp/hint_pid 2>/dev/null)"
