#!/bin/bash
grep -oE -e '--seq-length [0-9]+' /mnt/data/projects/chap11/megatron/logs/canonical.log | head -3
grep -oE -e 'inference-max-seq-length [0-9]+' /mnt/data/projects/chap11/megatron/logs/canonical.log | head -3
grep -iE -e 'busy' -e 'stall' -e 'hang' -e 'RoPE' -e 'rope' /mnt/data/projects/chap11/megatron/logs/canonical.log | head -5
echo "=== step markers ==="
grep -E -e 'iteration' -e 'Iteration' /mnt/data/projects/chap11/megatron/logs/canonical.log | tail -5
echo "=== lines count ==="
wc -l /mnt/data/projects/chap11/megatron/logs/canonical.log
