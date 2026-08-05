#!/bin/bash
echo "=== grad norms per iteration ==="
grep -oE 'iteration +[0-9]+.*grad norm: [0-9.]+' /mnt/data/projects/chap11/megatron/logs/meg2_smoke.log 2>/dev/null | sed -E 's/.*iteration +([0-9]+).*grad norm: ([0-9.]+).*/\1:\2/' | tr '\n' ' '
echo
echo "=== last log lines ==="
tail -c 900 /mnt/data/projects/chap11/megatron/logs/meg2_smoke.log 2>/dev/null | tr '\r' '\n' | tail -6
echo "=== procs ==="
ps aux | grep -E 'meg2_smoke|train_rl' | grep -v grep | wc -l
