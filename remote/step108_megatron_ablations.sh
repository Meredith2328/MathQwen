#!/bin/bash
# Megatron-LM GRPO ablations: G, KL beta, LR (serial, GPU-locked).
# Shorter protocol: EXIT_INTERVAL=16 steps (vs canonical 24).
# NOTE: exit/save_interval must be divisible by G*PROMPTS_PER_STEP/global_batch
# (=4 for G=4, 8 for G=8, 16 for G=16) -> 16 works for all.
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/megatron
export EVAL_PY=/mnt/data/envs/megatron/bin/python
export EVAL_N=200

run() {
  local exp=$1; shift
  local envs="$*"
  echo "=== launching megatron ablation $exp $(date) ==="
  bash /mnt/data/scripts/run_exp.sh megatron "$exp" all \
    "EXP_NAME=$exp EXIT_INTERVAL=16 SAVE_INTERVAL=16 PROMPTS_PER_STEP=64 G=8 KL_BETA=0.001 LR=1e-6 MAX_SEQ=1024 INF_MAX_REQS=64 BUFFER_GB=4 $envs bash /mnt/data/projects/chap11/megatron/run_qwen3_0_6b_grpo.sh" \
    "" "" "megatron native GRPO ablation $exp"
  # export to HF + evaluate (custom export is required for mcore checkpoints)
  bash /mnt/data/scripts/step91_megatron_eval.sh "$exp"
  echo "=== megatron ablation $exp done $(date) ==="
}

run meg_g4   G=4
run meg_g16  G=16
run meg_beta0  KL_BETA=0.0
run meg_beta01 KL_BETA=0.01
run meg_lr5e6  LR=5e-6
echo "=== all megatron ablations done $(date) ==="
