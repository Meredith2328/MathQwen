#!/bin/bash
# Generic GRPO ablation launcher:
#   step412_launch_grpo2.sh <exp> <reward-mode> <init-adapter|none> <num-gen> <temp> <beta> <max-steps> <lr>
set -u
EXP=$1
MODE=$2
INIT=$3
NGEN=$4
TEMP=$5
BETA=$6
STEPS=$7
LR=$8
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT=agenticrl
export HF_HUB_OFFLINE=1
cd /mnt/data/projects/chap11
mkdir -p logs
OUT=/mnt/data/projects/chap11/agent_math/models/${EXP}
EXTRA=""
if [ "$INIT" = "none" ]; then
  EXTRA="--init-adapter __none__"
else
  EXTRA="--init-adapter /mnt/data/projects/chap11/agent_math/models/${INIT}"
fi
setsid bash -c "nohup /mnt/data/envs/ds/bin/accelerate launch --num_processes 2 --main_process_port 29512 \
  /mnt/data/scripts/step405_grpo_multistep.py \
  --out ${OUT} --exp ${EXP} --reward-mode ${MODE} \
  --num-gen ${NGEN} --temperature ${TEMP} --top-p 0.95 --beta ${BETA} --lr ${LR} \
  --max-steps ${STEPS} --wandb ${EXTRA} \
  > /mnt/data/projects/chap11/logs/${EXP}.log 2>&1 < /dev/null & echo \$! > /tmp/${EXP}_pid"
sleep 5
echo "pid: $(cat /tmp/${EXP}_pid 2>/dev/null)"
