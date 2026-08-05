#!/bin/bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
echo "=== verl/ray procs ==="
ps aux | grep -E 'ray|verl|main_ppo' | grep -v grep | wc -l
ps aux | grep -E 'ray|verl|main_ppo' | grep -v grep | head -5
