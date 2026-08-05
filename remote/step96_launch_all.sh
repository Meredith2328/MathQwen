#!/bin/bash
set -u
setsid nohup bash /mnt/data/scripts/step86_ds_ablations2.sh > /mnt/data/logs/ds_ablations2.log 2>&1 < /dev/null &
setsid nohup bash /mnt/data/scripts/step90_megatron_canonical.sh > /mnt/data/logs/megatron_canonical.log 2>&1 < /dev/null &
setsid nohup bash /mnt/data/scripts/step88_verl_canonical.sh > /mnt/data/logs/verl_canonical.log 2>&1 < /dev/null &
setsid nohup bash /mnt/data/scripts/step94_verl_ablations.sh > /mnt/data/logs/verl_ablations.log 2>&1 < /dev/null &
echo "launched all"
sleep 5
ps aux | grep -E 'step86|step90|step88|step94' | grep -v grep | wc -l
