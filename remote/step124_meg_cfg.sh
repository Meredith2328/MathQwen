#!/bin/bash
head -c 2000000 /mnt/data/projects/chap11/megatron/logs/canonical.log | grep -E 'attention-backend|transformer-impl|--bf16|grpo-group-size|train-samples' | head -8
