#!/bin/bash
for e in base canonical meg_g4 meg_g16 meg_beta0 meg_beta01 meg_lr5e6; do
  if [ "$e" = "base" ]; then f=/mnt/data/models/Qwen3-0.6B/model.safetensors; else f=/mnt/data/projects/chap11/megatron/hf_export/$e/model.safetensors; fi
  echo -n "$e: "
  sha256sum "$f" | cut -c1-24
done
echo "=== export log (megabl2) ==="
grep -E 'export|loading weights from|saved HF' /mnt/data/logs/megabl2_run.log 2>/dev/null | head -20
