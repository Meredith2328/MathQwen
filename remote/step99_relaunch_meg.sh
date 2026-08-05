#!/bin/bash
setsid nohup bash /mnt/data/scripts/step90_megatron_canonical.sh > /mnt/data/logs/megatron_canonical.log 2>&1 < /dev/null &
echo "relaunched"
sleep 3
ps aux | grep step90 | grep -v grep | wc -l
