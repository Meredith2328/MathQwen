#!/bin/bash
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/deepspeed
export EVAL_PY=/mnt/data/envs/ds/bin/python

bash /mnt/data/scripts/run_exp.sh deepspeed baseline_zero2 all \
  "cd /mnt/data/projects/chap11/deepspeed && /mnt/data/envs/ds/bin/accelerate launch --config_file ds_zero2.yaml --num_processes 2 train_grpo.py --exp baseline_zero2 --model /mnt/data/models/Qwen3-0.6B --max-samples 500 --epochs 3 --batch-size 16 --max-completion-length 512 --num-generations 8 --lr 1e-6 --beta 0.001 --reward accuracy --output-dir /mnt/data/projects/chap11/deepspeed/models" \
  "" "" "canonical baseline zeRO-2 2gpu 500samples G8 lr1e-6 beta0.001"
