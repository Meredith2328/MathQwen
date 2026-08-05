#!/bin/bash
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/verl
export EVAL_PY=/mnt/data/envs/verl/bin/python

bash /mnt/data/scripts/run_exp.sh verl canonical all \
  "cd /mnt/data/projects/chap11/verl && EXPERIMENT_NAME=qwen3_0_6b_grpo_canonical TOTAL_EPOCHS=3 TRAIN_BATCH_SIZE=32 PPO_MINI_BATCH_SIZE=32 PPO_MAX_TOKEN_LEN_PER_GPU=8192 ROLLOUT_N=8 ACTOR_LR=1e-6 KL_LOSS_COEF=0.001 MAX_RESPONSE_LENGTH=512 NGPUS_PER_NODE=2 ROLLOUT_TP=1 ROLLOUT_GPU_MEM_UTIL=0.45 bash run_qwen3_0_6b_fsdp.sh" \
  "" "" "verl canonical GRPO 2gpu"

echo "=== verl canonical done $(date) ==="
