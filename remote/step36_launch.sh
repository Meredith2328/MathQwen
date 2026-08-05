#!/bin/bash
setsid nohup bash /mnt/data/scripts/step36_ds_deps.sh > /mnt/data/logs/ds_deps.log 2>&1 < /dev/null &
echo launched
