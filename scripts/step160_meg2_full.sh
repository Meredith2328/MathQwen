#!/bin/bash
# Megatron rerun with unified reward (numeric extraction, tolerance 1e-4).
# Canonical (24 iters) then 5 ablations (16 iters).
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/megatron
export EVAL_PY=/mnt/data/envs/megatron/bin/python

run() {
  local exp=$1; shift
  local envs="$*"
  echo "=== launching megatron2 $exp $(date) ==="
  bash /mnt/data/scripts/run_exp.sh megatron "$exp" all \
    "EXP_NAME=$exp EXIT_INTERVAL=16 SAVE_INTERVAL=16 PROMPTS_PER_STEP=64 G=8 KL_BETA=0.001 LR=1e-6 MAX_SEQ=1024 INF_MAX_REQS=64 BUFFER_GB=4 $envs bash /mnt/data/projects/chap11/megatron/run_qwen3_0_6b_grpo.sh" \
    "" "" "megatron unified-reward $exp"
  bash /mnt/data/scripts/step91_megatron_eval.sh "$exp"
  echo "=== megatron2 $exp done $(date) ==="
}

echo "=== canonical (24 iters) ==="
export EVAL_N=500
bash /mnt/data/scripts/run_exp.sh megatron meg2_canonical all \
  "EXP_NAME=meg2_canonical EXIT_INTERVAL=24 SAVE_INTERVAL=8 PROMPTS_PER_STEP=64 G=8 KL_BETA=0.001 LR=1e-6 MAX_SEQ=1024 INF_MAX_REQS=64 BUFFER_GB=4 bash /mnt/data/projects/chap11/megatron/run_qwen3_0_6b_grpo.sh" \
  "" "" "megatron unified-reward canonical 2gpu"
bash /mnt/data/scripts/step91_megatron_eval.sh meg2_canonical

export EVAL_N=200
run meg2_g4   G=4
run meg2_g16  G=16
run meg2_beta0  KL_BETA=0.0
run meg2_beta01 KL_BETA=0.01
run meg2_lr5e6  LR=5e-6
echo "=== all megatron2 runs done $(date) ==="
