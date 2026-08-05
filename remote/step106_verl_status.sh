#!/bin/bash
echo "=== progress ==="
tail -c 4000 /mnt/data/projects/chap11/verl/logs/canonical.log | tr '\r' '\n' | grep -E 'Training Progress' | tail -2
echo "=== ckpt dir ==="
ls /mnt/data/projects/chap11/verl/ckpt/qwen3_0_6b_grpo_canonical/ 2>/dev/null
echo "=== gpu csv ==="
tail -n 3 /mnt/data/projects/chap11/verl/logs/canonical_gpu.csv
echo "=== ps ==="
pgrep -f 'verl.trainer.main_ppo' >/dev/null && echo RUNNING || echo DONE
