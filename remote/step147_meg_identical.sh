#!/bin/bash
echo "=== eval hashes ==="
sha1sum /mnt/data/projects/chap11/results/megatron/meg_*_eval.json
echo "=== exported model sizes ==="
for e in meg_g4 meg_g16 meg_beta0 meg_beta01 meg_lr5e6 canonical; do
  f=/mnt/data/projects/chap11/megatron/hf_export/$e/model.safetensors
  if [ -f "$f" ]; then
    ls -la "$f" | awk '{print $NF, $5}'
  else
    echo "MISSING $f"
  fi
done
echo "=== model dirs ==="
ls -la /mnt/data/projects/chap11/megatron/hf_export/ 2>/dev/null | head -12
