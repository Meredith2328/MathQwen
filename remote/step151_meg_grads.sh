#!/bin/bash
for e in canonical meg_g4 meg_g16 meg_beta0 meg_beta01 meg_lr5e6; do
  echo "==== $e ===="
  grep -E -e 'iteration +[0-9]+' /mnt/data/projects/chap11/megatron/logs/$e.log 2>/dev/null | grep -oE -e 'grad norm: [0-9.]+' -e 'rl/pi_over_pi_old: [0-9.]+' -e 'lm loss: [0-9.]+' -e 'rl/kl_term: [0-9.]+' | sort | uniq -c | head -8
  echo "-- last iter line --"
  grep -E -e 'iteration +[0-9]+' /mnt/data/projects/chap11/megatron/logs/$e.log 2>/dev/null | tail -1 | cut -c1-200
done
