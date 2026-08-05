#!/bin/bash
# Experiment 1: parameter scaling - QLoRA SFT on Qwen2.5-72B (4-bit NF4, ZeRO-3 + CPU offload, 2 GPU).
set -u
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/qlora
export EVAL_PY=/mnt/data/envs/ds/bin/python
export EVAL_N=100
export WANDB_PROJECT=agenticrl

echo "=== prep data ==="
/mnt/data/envs/ds/bin/python /mnt/data/scripts/step208_qlora_prep.py

EXP=${1:-qlora_70b_sft}
bash /mnt/data/scripts/run_exp.sh qlora "$EXP" all \
  "cd /mnt/data/projects/chap11/qlora && /mnt/data/envs/ds/bin/python /mnt/data/scripts/step209_qlora_train.py --exp $EXP --max-steps 40 --batch 1 --grad-accum 8 --lora-r 16 --wandb" \
  "" "" "QLoRA 70B SFT 2gpu"

# custom 4-bit eval (run_exp's default eval can't load 4-bit)
ADAPTER=/mnt/data/projects/chap11/qlora/models/$EXP
/mnt/data/envs/ds/bin/python /mnt/data/scripts/step212_qlora_eval.py \
  --model /home/ubuntu/hf_cache/hub/models--unsloth--Qwen2.5-72B-Instruct-bnb-4bit/snapshots/main \
  --adapter "$ADAPTER" --n ${EVAL_N:-100} --max-new-tokens 512 \
  --out /mnt/data/projects/chap11/results/qlora/${EXP}_eval.json
echo "=== qlora done $(date) ==="
