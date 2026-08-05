#!/bin/bash
# Verl ablations: n(rollout), kl, lr, batch, vLLM gpu_memory_utilization
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/verl
export EVAL_PY=/mnt/data/envs/verl/bin/python
export EVAL_N=200

run() {
  local exp=$1; shift
  bash /mnt/data/scripts/run_exp.sh verl "$exp" all \
    "cd /mnt/data/projects/chap11/verl && EXPERIMENT_NAME=$exp TOTAL_EPOCHS=2 TRAIN_BATCH_SIZE=64 PPO_MINI_BATCH_SIZE=64 PPO_MAX_TOKEN_LEN_PER_GPU=8192 ROLLOUT_GPU_MEM_UTIL=0.45 MAX_RESPONSE_LENGTH=512 NGPUS_PER_NODE=2 ROLLOUT_TP=1 $* bash run_qwen3_0_6b_fsdp.sh" \
    "" "" "verl ablation $exp"
  bash /mnt/data/scripts/step95_verl_eval.sh "$exp"
}

run verl_n4   ROLLOUT_N=4
run verl_n16  ROLLOUT_N=16
run verl_kl0  KL_LOSS_COEF=0.0
run verl_kl01 KL_LOSS_COEF=0.01
run verl_lr5e7 ACTOR_LR=5e-7
run verl_b128 TRAIN_BATCH_SIZE=128 PPO_MINI_BATCH_SIZE=128
run verl_gmem03 ROLLOUT_GPU_MEM_UTIL=0.3
run verl_gmem09 ROLLOUT_GPU_MEM_UTIL=0.9
echo "=== verl ablations done $(date) ==="
