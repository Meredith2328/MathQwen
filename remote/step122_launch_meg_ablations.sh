#!/bin/bash
# Launch Megatron ablations detached (survives SSH disconnect).
set -u
cd /mnt/data/scripts
setsid bash -c 'nohup bash /mnt/data/scripts/step108_megatron_ablations.sh > /mnt/data/logs/meg_ablations_run.log 2>&1 < /dev/null & echo $! > /tmp/meg_abl_pid'
sleep 8
echo "pid: $(cat /tmp/meg_abl_pid 2>/dev/null)"
ps -p $(cat /tmp/meg_abl_pid 2>/dev/null) -o pid,stat,etime,cmd 2>/dev/null | tail -1
tail -n 5 /mnt/data/logs/meg_ablations_run.log 2>/dev/null
