#!/bin/bash
# Launch verl ablations detached (survives SSH disconnect).
set -u
cd /mnt/data/scripts
setsid bash -c 'nohup bash /mnt/data/scripts/step94_verl_ablations.sh > /mnt/data/logs/verl_ablations_run.log 2>&1 < /dev/null & echo $! > /tmp/verl_abl_pid'
sleep 10
echo "pid: $(cat /tmp/verl_abl_pid 2>/dev/null)"
ps -p $(cat /tmp/verl_abl_pid 2>/dev/null) -o pid,stat,etime,cmd 2>/dev/null | tail -1
tail -n 5 /mnt/data/logs/verl_ablations_run.log 2>/dev/null
