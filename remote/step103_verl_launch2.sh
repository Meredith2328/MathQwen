#!/bin/bash
set -u
cd /mnt/data/scripts
setsid bash -c 'nohup bash /mnt/data/scripts/step88_verl_canonical.sh > /mnt/data/logs/verl_canonical.log 2>&1 < /dev/null & echo $! > /tmp/verl_pid'
sleep 8
echo "pid: $(cat /tmp/verl_pid 2>/dev/null)"
ps -p $(cat /tmp/verl_pid 2>/dev/null) -o pid,stat,cmd 2>/dev/null | tail -1
cat /mnt/data/logs/verl_canonical.log 2>/dev/null | head -5
