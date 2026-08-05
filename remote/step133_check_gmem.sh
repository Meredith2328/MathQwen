#!/bin/bash
echo "=== gmem03 json ==="
cat /mnt/data/projects/chap11/results/verl/verl_gmem03.json | head -24
echo "=== gmem09 oom trace ==="
grep -iE -e 'out of memory' -e 'OOM' -e 'CUDA' /mnt/data/projects/chap11/verl/logs/verl_gmem09.log | tail -4
echo "=== gmem09 json ==="
cat /mnt/data/projects/chap11/results/verl/verl_gmem09.json | head -14
