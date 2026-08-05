#!/bin/bash
echo "=== gsm8k.yaml ==="
cat /mnt/data/projects/chap11/megatron/gsm8k.yaml
echo
for e in meg_g4 meg_g16 meg_beta0 canonical; do
  echo "==== $e reward/inference lines ===="
  grep -iE -e 'reward' -e 'inference' -e 'rollout' /mnt/data/projects/chap11/megatron/logs/$e.log 2>/dev/null | grep -vE -e 'FutureWarning' -e 'UserWarning' | tail -6
done
