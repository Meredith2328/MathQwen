#!/bin/bash
grep -n -e 'structured' -e 'tool_processor' -e 'batch_decode' -e 'decode(' /mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py | head -30
