#!/bin/bash
set -u
export WANDB_API_KEY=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
cd /mnt/data/scripts
setsid bash -c 'nohup /mnt/data/envs/verl/bin/python /mnt/data/scripts/step164_wandb_artifact.py > /mnt/data/logs/wandb_artifact.log 2>&1 < /dev/null & echo $! > /tmp/wandb_art_pid'
sleep 5
echo "pid: $(cat /tmp/wandb_art_pid 2>/dev/null)"
ps -p $(cat /tmp/wandb_art_pid 2>/dev/null) -o pid,stat,etime 2>/dev/null | tail -1
