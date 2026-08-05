#!/bin/bash
set -u
setsid nohup bash /mnt/data/scripts/step88_verl_canonical.sh > /mnt/data/logs/verl_canonical.log 2>&1 < /dev/null &
echo "verl canonical relaunched"
