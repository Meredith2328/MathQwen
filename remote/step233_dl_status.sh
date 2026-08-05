#!/bin/bash
echo "=== dl procs ==="
ps aux | grep -E 'step206|python -' | grep -v grep | head -4
echo "=== cache ==="
du -sh /home/ubuntu/hf_cache 2>/dev/null
echo "=== log mtime ==="
ls -la /mnt/data/logs/dl_70b.log
tail -c 150 /mnt/data/logs/dl_70b.log | tr '\r' '\n' | tail -2
