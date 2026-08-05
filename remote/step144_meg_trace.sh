#!/bin/bash
for e in meg_g16 meg_lr5e6; do
  echo "======== $e ========"
  grep -nE -e 'Error' -e 'error' -e 'Traceback' -e 'raise' -e 'Exception' -e 'Killed' -e 'failed' /mnt/data/projects/chap11/megatron/logs/$e.log | head -12
  echo
done
