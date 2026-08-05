#!/bin/bash
cat /mnt/data/logs/dl_70b.log
echo "=== procs ==="
ps aux | grep -E 'step206|python -' | grep -v grep | head -3
