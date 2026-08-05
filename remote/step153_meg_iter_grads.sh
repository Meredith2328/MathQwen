#!/bin/bash
for e in canonical meg_g4 meg_g16 meg_beta0 meg_beta01 meg_lr5e6; do
  echo "==== $e ===="
  grep -E -e 'iteration +[0-9]+' /mnt/data/projects/chap11/megatron/logs/$e.log 2>/dev/null | grep -oE -e 'iteration +[0-9]+.*grad norm: [0-9.]+' | sed -E 's/.*iteration +([0-9]+).*grad norm: ([0-9.]+).*/\1:\2/' | tr '\n' ' '
  echo
done
