#!/bin/bash
for e in meg_g16 meg_beta0 meg_beta01 meg_lr5e6; do
  echo "======== $e ========"
  tail -n 20 /mnt/data/projects/chap11/megatron/logs/$e.log 2>/dev/null
  echo
done
