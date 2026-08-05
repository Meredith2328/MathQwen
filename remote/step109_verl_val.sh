#!/bin/bash
echo "=== val acc (last 10) ==="
grep -o 'val-core/openai/gsm8k/acc/mean@1:np.float64([0-9.]*)' /mnt/data/projects/chap11/verl/logs/canonical.log | tail -10
echo "=== progress ==="
tail -c 2000 /mnt/data/projects/chap11/verl/logs/canonical.log | tr '\r' '\n' | grep -E 'Training Progress' | tail -1
echo "=== ps ==="
pgrep -f 'verl.trainer.main_ppo' >/dev/null && echo RUNNING || echo DONE
