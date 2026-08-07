#!/bin/bash
touch /mnt/data/logs_setup_env.log /mnt/data/logs_setup_model.log
export PATH=/mnt/data/miniconda3/bin:$PATH
cd /tmp
setsid bash -c 'nohup bash /tmp/step301_setup_ds_env.sh > /mnt/data/logs_setup_env.log 2>&1 < /dev/null & echo $! > /tmp/env_pid'
setsid bash -c 'nohup bash /tmp/step302_dl_model.sh > /mnt/data/logs_setup_model.log 2>&1 < /dev/null & echo $! > /tmp/model_pid'
sleep 8
echo "env pid: $(cat /tmp/env_pid 2>/dev/null)"
echo "model pid: $(cat /tmp/model_pid 2>/dev/null)"
ls -la /mnt/data/*.log
echo "=== procs ==="
ps aux | grep -E 'step301|step302|miniconda3/bin/python|pip install' | grep -v grep | head -5
