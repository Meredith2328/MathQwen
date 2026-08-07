#!/bin/bash
/mnt/data/envs/ds/bin/python /tmp/step347_patch_trl_tools.py
grep -c 'PATCH: plain-text' /mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py
/mnt/data/envs/ds/bin/python -c 'import trl.trainer.grpo_trainer; print("import ok")'
