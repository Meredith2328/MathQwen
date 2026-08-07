#!/bin/bash
grep -n 'def _tokenize_prompts' /mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py | head -1
