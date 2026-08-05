#!/bin/bash
LOG=$(find /home/ubuntu/.nemo_run/experiments -name 'combined.log' -mmin -10 -type f | xargs ls -t 2>/dev/null | head -1)
echo "LOG=$LOG"
tail -35 "$LOG"
