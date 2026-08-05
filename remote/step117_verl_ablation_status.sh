#!/bin/bash
echo "=== latest verl exp logs ==="
ls -t /mnt/data/projects/chap11/verl/logs/verl_*.log 2>/dev/null | head -3
for f in $(ls -t /mnt/data/projects/chap11/verl/logs/verl_*.log 2>/dev/null | head -2); do
  echo "---- $f"
  tail -c 2500 "$f" | tr '\r' '\n' | grep -E 'Training Progress|step:[0-9]+ |exp .* start|exp .* done|Error|error' | tail -4
done
echo "=== process ==="
pgrep -f 'verl.trainer.main_ppo' >/dev/null && echo RUNNING || echo IDLE
