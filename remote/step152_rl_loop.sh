#!/bin/bash
grep -n -e 'rl_' /mnt/data/projects/Megatron-LM/megatron/training/training.py | grep -v -e 'rl_profiler' -e 'rl_throughput' -e 'rl_loggable' | head -50
