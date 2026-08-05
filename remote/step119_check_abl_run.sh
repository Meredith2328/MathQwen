#!/bin/bash
echo "=== step94 / verl procs ==="
ps aux | grep -E 'step94|verl.trainer.main_ppo|run_exp.sh verl' | grep -v grep | head -8
echo "=== wrapper log ==="
ls -la /mnt/data/logs/verl_ablations_run.log
tail -n 10 /mnt/data/logs/verl_ablations_run.log
echo "=== latest verl exp logs (mtime) ==="
ls -lt /mnt/data/projects/chap11/verl/logs/verl_*.log 2>/dev/null | head -4
