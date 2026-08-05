#!/bin/bash
pkill -f 'pip install' 2>/dev/null || true
sleep 2
setsid nohup bash /mnt/data/scripts/step13_dl_wheels.sh > /mnt/data/logs/dl_wheels.log 2>&1 < /dev/null &
sleep 15
echo "--- dl log ---"
tail -8 /mnt/data/logs/dl_wheels.log 2>/dev/null
echo "--- curl procs ---"
ps aux | grep curl | grep -v grep | wc -l
