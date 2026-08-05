#!/bin/bash
grep -n -e 'def compute_score' -e 'def make_prefix' -e 'boxed' /mnt/data/projects/Megatron-LM/examples/rl/environments/math/math_agent.py | head -20
