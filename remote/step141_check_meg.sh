#!/bin/bash
echo "=== procs ==="
ps aux | grep -E 'meg_g4|train_rl|step108' | grep -v grep | head -5
echo "=== meg_g4 log tail ==="
tail -c 3000 /mnt/data/projects/chap11/megatron/logs/meg_g4.log 2>/dev/null | tr '\r' '\n' | tail -12
echo "=== iteration markers ==="
grep -E -e 'iteration +[0-9]+' /mnt/data/projects/chap11/megatron/logs/meg_g4.log 2>/dev/null | tail -3
