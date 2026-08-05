#!/bin/bash
# Protocol-matched reference for Verl ablations: canonical config (3 epoch, batch 32, G=8)
# but evaluated on 200 samples, same as ablation protocol.
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/verl
export EVAL_PY=/mnt/data/envs/verl/bin/python
export EVAL_N=200
EXP=verl_canonical200

bash /mnt/data/scripts/run_exp.sh verl "$EXP" all \
  "cd /mnt/data/projects/chap11/verl && EXPERIMENT_NAME=$EXP TOTAL_EPOCHS=3 TRAIN_BATCH_SIZE=32 PPO_MINI_BATCH_SIZE=32 PPO_MAX_TOKEN_LEN_PER_GPU=8192 ROLLOUT_GPU_MEM_UTIL=0.45 MAX_RESPONSE_LENGTH=512 NGPUS_PER_NODE=2 ROLLOUT_TP=1 ROLLOUT_N=8 bash run_qwen3_0_6b_fsdp.sh" \
  "" "" "verl canonical-200 reference"
bash /mnt/data/scripts/step95_verl_eval.sh "$EXP"
echo "=== verl canonical-200 done $(date) ==="
