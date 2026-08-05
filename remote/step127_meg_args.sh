#!/bin/bash
echo "=== cmd env MAX_SEQ ==="
grep -oE 'MAX_SEQ=[0-9]+' /mnt/data/projects/chap11/megatron/logs/canonical.log | head -2
echo "=== seq mentions ==="
grep -nE -e 'sequence' -e 'seq_length' -e 'seq-len' /mnt/data/projects/chap11/megatron/logs/canonical.log | head -8
echo "=== first iteration marker ==="
grep -E -e 'iteration +[0-9]+' /mnt/data/projects/chap11/megatron/logs/canonical.log | head -4
echo "=== log start of training args ==="
grep -nE -e '^\s+[a-z_]+:' /mnt/data/projects/chap11/megatron/logs/canonical.log | head -10
