#!/bin/bash
# Second batch: canonical-200, DDP, ZeRO-3, 1-GPU scaling
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/deepspeed
export EVAL_PY=/mnt/data/envs/ds/bin/python
export EVAL_N=200

CMD_BASE="cd /mnt/data/projects/chap11/deepspeed && /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 train_grpo.py --max-samples 200 --epochs 3 --batch-size 32 --max-completion-length 256 --num-generations 8 --lr 1e-6 --beta 0.001 --reward accuracy --model /mnt/data/models/Qwen3-0.6B --output-dir /mnt/data/projects/chap11/deepspeed/models"

bash /mnt/data/scripts/run_exp.sh deepspeed ds_canonical200 all \
  "cd /mnt/data/projects/chap11/deepspeed && /mnt/data/envs/ds/bin/accelerate launch --config_file ds_zero2.yaml --num_processes 2 train_grpo.py --exp ds_canonical200 --max-samples 200 --epochs 3 --batch-size 32 --max-completion-length 256 --num-generations 8 --lr 1e-6 --beta 0.001 --reward accuracy --model /mnt/data/models/Qwen3-0.6B --output-dir /mnt/data/projects/chap11/deepspeed/models" \
  /mnt/data/models/Qwen3-0.6B /mnt/data/projects/chap11/deepspeed/models/ds_canonical200 "DS canonical @200"

bash /mnt/data/scripts/run_exp.sh deepspeed ds_ddp all \
  "cd /mnt/data/projects/chap11/deepspeed && /mnt/data/envs/ds/bin/accelerate launch --config_file ddp.yaml --num_processes 2 train_grpo.py --exp ds_ddp --max-samples 200 --epochs 3 --batch-size 32 --max-completion-length 256 --num-generations 8 --lr 1e-6 --beta 0.001 --reward accuracy --model /mnt/data/models/Qwen3-0.6B --output-dir /mnt/data/projects/chap11/deepspeed/models" \
  /mnt/data/models/Qwen3-0.6B /mnt/data/projects/chap11/deepspeed/models/ds_ddp "DS DDP 2gpu"

bash /mnt/data/scripts/run_exp.sh deepspeed ds_zero3 all \
  "cd /mnt/data/projects/chap11/deepspeed && /mnt/data/envs/ds/bin/accelerate launch --config_file ds_zero3.yaml --num_processes 2 train_grpo.py --exp ds_zero3 --max-samples 200 --epochs 3 --batch-size 32 --max-completion-length 256 --num-generations 8 --lr 1e-6 --beta 0.001 --reward accuracy --model /mnt/data/models/Qwen3-0.6B --output-dir /mnt/data/projects/chap11/deepspeed/models" \
  /mnt/data/models/Qwen3-0.6B /mnt/data/projects/chap11/deepspeed/models/ds_zero3 "DS ZeRO-3 2gpu"

bash /mnt/data/scripts/run_exp.sh deepspeed ds_1gpu any1 \
  "cd /mnt/data/projects/chap11/deepspeed && /mnt/data/envs/ds/bin/accelerate launch --num_processes 1 train_grpo.py --exp ds_1gpu --max-samples 200 --epochs 3 --batch-size 32 --max-completion-length 256 --num-generations 8 --lr 1e-6 --beta 0.001 --reward accuracy --model /mnt/data/models/Qwen3-0.6B --output-dir /mnt/data/projects/chap11/deepspeed/models" \
  /mnt/data/models/Qwen3-0.6B /mnt/data/projects/chap11/deepspeed/models/ds_1gpu "DS 1GPU scaling"

echo "=== DS batch2 done $(date) ==="
