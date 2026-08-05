#!/bin/bash
set -e
sed -i 's/self.override_config.get("attn_implementation", "flash_attention_2")/self.override_config.get("attn_implementation", "sdpa")/' /mnt/data/projects/verl/verl/workers/config/model.py
grep -n 'attn_implementation' /mnt/data/projects/verl/verl/workers/config/model.py
bash /mnt/data/scripts/step103_verl_launch2.sh
