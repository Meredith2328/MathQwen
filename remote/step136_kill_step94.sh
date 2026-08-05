#!/bin/bash
# Kill the accidentally relaunched step94 batch (verl_n4 re-run) and its ray workers.
pkill -f 'step94_verl_ablations.sh' 2>/dev/null
sleep 1
pkill -f 'verl.trainer.main_ppo' 2>/dev/null
sleep 3
pkill -f 'step94_verl_ablations.sh' 2>/dev/null
pkill -f 'verl.trainer.main_ppo' 2>/dev/null
sleep 5
echo "=== remaining ==="
ps aux | grep -E 'step94|main_ppo' | grep -v grep | head -5
echo "=== gpu ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
