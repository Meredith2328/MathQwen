#!/bin/bash
ps aux | grep -E 'step94|step129|step134|main_ppo' | grep -v grep | head -8
echo "=== gpu ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
