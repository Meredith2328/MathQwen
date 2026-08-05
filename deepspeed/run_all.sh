#!/bin/bash
# Sequential driver for the DeepSpeed experiment suite.
# Usage: bash run_all.sh [only:<exp>] [--noeval]
set -u
cd /mnt/data/projects/chap11/deepspeed
mkdir -p logs results

ONLY=""
if [ "${1:-}" != "" ]; then ONLY="$1"; fi

run() {
  local exp="$1"; shift
  if [ -n "$ONLY" ] && [ "$ONLY" != "only:$exp" ]; then return 0; fi
  echo "===== [$exp] $(date +%F_%T) start ====="
  bash run_exp.sh "$@" || echo "[$exp] FAILED rc=$?"
  echo "===== [$exp] $(date +%F_%T) end ====="
}

# smoke: 64 prompts, 2 steps, ZeRO-2
run smoke smoke all ds2 -- --max-samples 64 --steps 2 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16

# baseline: canonical, ZeRO-2, ~3 epochs (24 steps)
run baseline_zero2 baseline_zero2 all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --epochs 3

# distributed ablations (12 steps each)
run dist_ddp dist_ddp all ddp -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --steps 12
run dist_zero3 dist_zero3 all ds3 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --steps 12
run dist_zero3_offload dist_zero3_offload all ds3off -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --steps 12
run dist_1gpu dist_1gpu any1 single -- --max-samples 500 --per-device-batch 64 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --steps 12
run dist_2gpu_lrscale dist_2gpu_lrscale all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 0.000001414 --lora-r 16 --lora-alpha 32 --bf16 --steps 12

# algorithm ablations (12 steps)
run algo_g4 algo_g4 all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 4 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --steps 12
run algo_g16 algo_g16 all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 16 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --steps 12
run algo_beta0 algo_beta0 all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.0 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --steps 12
run algo_beta0p01 algo_beta0p01 all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.01 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --steps 12
run algo_lr5e-7 algo_lr5e-7 all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 0.0000005 --lora-r 16 --lora-alpha 32 --bf16 --steps 12
run algo_lr5e-6 algo_lr5e-6 all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 0.000005 --lora-r 16 --lora-alpha 32 --bf16 --steps 12

# reward ablations (12 steps)
run reward_acc_len reward_acc_len all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --steps 12 --reward acc_len
run reward_acc_format reward_acc_format all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --steps 12 --reward acc_format

# efficiency ablations (12 steps)
run eff_fp16 eff_fp16 all ds2fp16 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --fp16 --steps 12
run eff_compile eff_compile all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --torch-compile --steps 12
run eff_gradckpt eff_gradckpt all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 16 --lora-alpha 32 --bf16 --grad-checkpoint --steps 12
run eff_lora8 eff_lora8 all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 8 --lora-alpha 16 --bf16 --steps 12
run eff_lora32 eff_lora32 all ds2 -- --max-samples 500 --per-device-batch 32 \
  --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 32 --lora-alpha 64 --bf16 --steps 12

echo "===== run_all done $(date +%F_%T) ====="
