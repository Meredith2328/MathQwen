#!/bin/bash
set -u
setsid bash -c 'nohup bash /tmp/step302_dl_model.sh > /mnt/data/logs_setup_model.log 2>&1 < /dev/null & echo $! > /tmp/model_pid'
sleep 3
echo "model pid: $(cat /tmp/model_pid 2>/dev/null)"
