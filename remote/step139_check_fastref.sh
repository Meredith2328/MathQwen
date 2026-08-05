#!/bin/bash
echo "=== fastref json ==="
cat /mnt/data/projects/chap11/results/verl/verl_fastref.json 2>/dev/null | head -20
echo "=== wrapper tail ==="
tail -n 12 /mnt/data/logs/fastref_run.log 2>/dev/null
