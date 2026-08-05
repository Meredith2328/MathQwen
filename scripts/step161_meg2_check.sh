#!/bin/bash
echo "=== procs ==="
ps aux | grep -E 'step160|meg2_canonical|train_rl' | grep -v grep | head -4
echo "=== meg2_smoke result ==="
cat /mnt/data/projects/chap11/results/megatron/meg2_smoke.json 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("status"), d.get("metrics"))' 2>/dev/null
echo "=== canonical progress ==="
grep -oE 'iteration +[0-9]+.*grad norm: [0-9.]+' /mnt/data/projects/chap11/megatron/logs/meg2_canonical.log 2>/dev/null | sed -E 's/.*iteration +([0-9]+).*grad norm: ([0-9.]+).*/\1:\2/' | tr '\n' ' '
echo
echo "=== gpu ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
