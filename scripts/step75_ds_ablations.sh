#!/bin/bash
# DeepSpeed ablation runs (sequential, GPU-locked). Ablation protocol:
# 200 samples, per-device batch 32, G=8, max_completion 256, 3 epochs, ZeRO-2.
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/deepspeed
export EVAL_PY=/mnt/data/envs/ds/bin/python
export EVAL_N=200

BASE="cd /mnt/data/projects/chap11/deepspeed && /mnt/data/envs/ds/bin/accelerate launch --config_file ds_zero2.yaml --num_processes 2 train_grpo.py --max-samples 200 --epochs 3 --batch-size 32 --max-completion-length 256 --num-generations 8 --lr 1e-6 --beta 0.001 --reward accuracy --model /mnt/data/models/Qwen3-0.6B --output-dir /mnt/data/projects/chap11/deepspeed/models"

run() {
  local exp=$1; shift
  local extra="$1"; shift
  bash /mnt/data/scripts/run_exp.sh deepspeed "$exp" all \
    "$BASE --exp $exp $extra" \
    /mnt/data/models/Qwen3-0.6B /mnt/data/projects/chap11/deepspeed/models/$exp \
    "DS ablation $exp"
}

run ds_g4    "--num-generations 4"
run ds_g16   "--num-generations 16"
run ds_beta0 "--beta 0.0"
run ds_beta01 "--beta 0.01"
run ds_lr5e7 "--lr 5e-7"
run ds_lr5e6 "--lr 5e-6"
run ds_rew_len "--reward length_penalty"
run ds_rew_fmt "--reward format"
run ds_lora8 "--lora-r 8 --lora-alpha 16"
run ds_lora32 "--lora-r 32 --lora-alpha 64"
echo "=== all DS ablations done $(date) ==="
