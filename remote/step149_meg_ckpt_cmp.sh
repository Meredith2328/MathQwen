#!/bin/bash
for e in meg_g4 meg_beta01 meg_lr5e6 meg_g16 meg_beta0; do
  echo "==== $e ===="
  ls -la /mnt/data/projects/chap11/megatron/ckpt/$e/iter_0000016/ 2>/dev/null | head -8
done
echo "=== compare distcp shards (sha1 first 16 chars) ==="
for e in meg_g4 meg_g16 meg_beta0 meg_beta01 meg_lr5e6; do
  p=/mnt/data/projects/chap11/megatron/ckpt/$e/iter_0000016/__0_0.distcp
  echo -n "$e __0_0: "
  sha1sum "$p" | cut -c1-16
done
echo "=== g4 training log tail (2nd run) ==="
grep -E -e 'iteration +[0-9]+' /mnt/data/projects/chap11/megatron/logs/meg_g4.log | tail -3
