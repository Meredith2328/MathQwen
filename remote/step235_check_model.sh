#!/bin/bash
echo "=== dl log tail ==="
tail -c 500 /mnt/data/logs/dl_70b.log | tr '\r' '\n' | tail -4
echo "=== model dir ==="
ls -la /home/ubuntu/hf_cache/hub/models--unsloth--Qwen2.5-72B-Instruct-bnb-4bit/snapshots/main/ 2>/dev/null | head -25
echo "=== size ==="
du -sh /home/ubuntu/hf_cache/hub/models--unsloth--Qwen2.5-72B-Instruct-bnb-4bit 2>/dev/null
echo "=== procs ==="
ps aux | grep -E 'step206|python -' | grep -v grep | wc -l
