#!/bin/bash
tail -n 3 /mnt/data/logs_setup_deps.log 2>/dev/null
echo "--- pip procs ---"
ps aux | grep 'pip install' | grep -v grep | wc -l
echo "--- import check ---"
/mnt/data/envs/ds/bin/python -c 'import torch, transformers, trl, peft, accelerate, datasets, bitsandbytes, deepspeed, wandb; print(torch.__version__, transformers.__version__, trl.__version__, peft.__version__)' 2>&1 | tail -1
