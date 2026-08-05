#!/bin/bash
sed -n '100,150p' /mnt/data/projects/Megatron-LM/megatron/core/models/gpt/gpt_layer_specs.py
echo '--- attention arg ---'
grep -n -A6 "'--attention-backend'" /mnt/data/projects/Megatron-LM/megatron/training/arguments.py
echo '--- smoke log backend mentions ---'
grep -in 'attention backend\|attention_backend' /mnt/data/projects/chap11/megatron/logs/smoke.log | head -5
