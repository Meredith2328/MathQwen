#!/bin/bash
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/deepspeed
export EVAL_PY=/mnt/data/envs/ds/bin/python

bash /mnt/data/scripts/run_exp.sh deepspeed smoke_ddp all \
  "cd /mnt/data/projects/chap11/deepspeed && /mnt/data/envs/ds/bin/accelerate launch --config_file ddp.yaml --num_processes 2 train_grpo.py --exp smoke_ddp --model /mnt/data/models/Qwen3-0.6B --max-samples 64 --max-steps 2 --batch-size 8 --max-completion-length 256 --num-generations 8 --lr 1e-6 --beta 0.001 --reward accuracy --output-dir /mnt/data/projects/chap11/deepspeed/models" \
  "" "" "smoke DDP 2gpu"
