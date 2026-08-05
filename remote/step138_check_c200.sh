#!/bin/bash
echo "=== procs ==="
ps aux | grep -E 'canonical200|fastref|main_ppo' | grep -v grep | head -4
echo "=== c200 progress ==="
tail -c 2000 /mnt/data/projects/chap11/verl/logs/verl_canonical200.log 2>/dev/null | tr '\r' '\n' | grep -E 'Training Progress|val-core|exp .*done' | tail -3
echo "=== c200 result ==="
cat /mnt/data/projects/chap11/results/verl/verl_canonical200.json 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('status'), d.get('metrics'))" 2>/dev/null
echo "=== gpu ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
