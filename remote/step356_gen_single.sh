#!/bin/bash
grep -n 'def _generate_single_turn' /mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py | head -1
