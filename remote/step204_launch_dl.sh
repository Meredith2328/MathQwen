#!/bin/bash
set -u
cd /mnt/data/scripts
setsid bash -c 'nohup bash /mnt/data/scripts/step203_dl_70b.sh > /mnt/data/logs/dl_70b.log 2>&1 < /dev/null & echo $! > /tmp/dl70b_pid'
sleep 8
echo "pid: $(cat /tmp/dl70b_pid 2>/dev/null)"
ps -p $(cat /tmp/dl70b_pid 2>/dev/null) -o pid,stat,etime 2>/dev/null | tail -1
