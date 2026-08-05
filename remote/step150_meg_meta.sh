#!/bin/bash
for e in meg_g4 meg_g16 meg_beta0 meg_beta01 meg_lr5e6; do
  echo "==== $e metadata.json ===="
  cat /mnt/data/projects/chap11/megatron/ckpt/$e/iter_0000016/metadata.json 2>/dev/null
  echo
  echo "--- .metadata head ---"
  head -c 400 /mnt/data/projects/chap11/megatron/ckpt/$e/iter_0000016/.metadata 2>/dev/null
  echo
done
echo "=== export section for meg_g4 from launcher log ==="
awk '/export meg_g4/,/eval meg_g4/' /mnt/data/logs/megabl2_run.log 2>/dev/null | head -40
