#!/bin/bash
ps aux | grep -E 'step301|pip install' | grep -v grep | head -4
echo "=== env log ==="
tail -n 4 /mnt/data/logs_setup_env.log
echo "=== model log ==="
tail -c 300 /mnt/data/logs_setup_model.log | tr '\r' '\n' | tail -2
du -sh /mnt/data/models/Qwen3-0.6B /mnt/data/envs 2>/dev/null
