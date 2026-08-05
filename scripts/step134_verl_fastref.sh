#!/bin/bash
# Fast-protocol reference for Verl ablations: 2 epoch, batch 64, G=8, defaults.
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/verl
export EVAL_PY=/mnt/data/envs/verl/bin/python
export EVAL_N=200
EXP=verl_fastref

bash /mnt/data/scripts/run_exp.sh verl "$EXP" all \
  "cd /mnt/data/projects/chap11/verl && EXPERIMENT_NAME=$EXP TOTAL_EPOCHS=2 TRAIN_BATCH_SIZE=64 PPO_MINI_BATCH_SIZE=64 PPO_MAX_TOKEN_LEN_PER_GPU=8192 ROLLOUT_GPU_MEM_UTIL=0.45 MAX_RESPONSE_LENGTH=512 NGPUS_PER_NODE=2 ROLLOUT_TP=1 ROLLOUT_N=8 bash run_qwen3_0_6b_fsdp.sh" \
  "" "" "verl fast-protocol reference"
bash /mnt/data/scripts/step95_verl_eval.sh "$EXP"
echo "=== verl fastref done $(date) ==="
