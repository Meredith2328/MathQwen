#!/bin/bash
/mnt/data/envs/ds/bin/python /tmp/step352_patch_decode.py
grep -c 'skip_special_tokens=not self.tools' /mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py
bash /tmp/step350_run_smoke.sh
