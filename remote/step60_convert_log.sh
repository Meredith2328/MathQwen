#!/bin/bash
export PATH=/mnt/data/envs/megatron/bin:/mnt/data/miniconda3/bin:$PATH
export VIRTUAL_ENV=/mnt/data/envs/megatron
echo '--- nemo experiments ---'
find ~/.nemo/experiments -maxdepth 3 -type d 2>/dev/null | tail -5
LOG=$(find ~/.nemo/experiments -name '*.log' -mmin -30 -type f 2>/dev/null | xargs ls -t 2>/dev/null | head -1)
echo "log: $LOG"
tail -80 "$LOG"
