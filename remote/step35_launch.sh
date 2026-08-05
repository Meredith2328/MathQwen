#!/bin/bash
setsid nohup bash /mnt/data/scripts/step35_eval_original.sh > /mnt/data/logs/eval_original.log 2>&1 < /dev/null &
echo launched
