#!/bin/bash
set -u
export WANDB_API_KEY="${WANDB_API_KEY:-}"
cd /mnt/data/scripts
setsid bash -c 'nohup bash /mnt/data/scripts/step213_qlora_launch.sh > /mnt/data/logs/qlora_run.log 2>&1 < /dev/null & echo $! > /tmp/qlora_pid'
sleep 8
echo "pid: $(cat /tmp/qlora_pid 2>/dev/null)"
ps -p $(cat /tmp/qlora_pid 2>/dev/null) -o pid,stat,etime 2>/dev/null | tail -1
