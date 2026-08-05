#!/bin/bash
set -u
cd /mnt/data/scripts
setsid bash -c 'nohup /mnt/data/envs/ds/bin/pip install -q modelscope > /mnt/data/logs/ms_install.log 2>&1 < /dev/null & echo $! > /tmp/ms_pid'
sleep 5
echo "pid: $(cat /tmp/ms_pid 2>/dev/null)"
ps -p $(cat /tmp/ms_pid 2>/dev/null) -o pid,stat,etime 2>/dev/null | tail -1
