#!/bin/bash
set -u
cd /mnt/data/projects/chap11
PY=/mnt/data/envs/ds/bin/python
C=/mnt/data/scripts/step425_collect_trajectories.py
OUT=/mnt/data/projects/chap11/results/agent_math
mkdir -p logs

$PY $C --tag base --queries easy,multi,hard,multitool --out $OUT/traj_base.json 2>&1 | tail -2
$PY $C --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_multistep --tag sft_multi \
  --queries easy,multi,hard --out $OUT/traj_sft_multi.json 2>&1 | tail -2
$PY $C --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_multistep --tag grpo_multi \
  --queries easy,multi,hard --out $OUT/traj_grpo_multi.json 2>&1 | tail -2
$PY $C --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_hard --tag sft_hard \
  --queries hard --out $OUT/traj_sft_hard.json 2>&1 | tail -2
$PY $C --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_hard --tag grpo_hard \
  --queries hard --out $OUT/traj_grpo_hard.json 2>&1 | tail -2
if [ -d /mnt/data/projects/chap11/agent_math/models/agent_sft_multitool ]; then
  $PY $C --adapter /mnt/data/projects/chap11/agent_math/models/agent_sft_multitool --tag sft_mt \
    --queries multitool --out $OUT/traj_sft_mt.json 2>&1 | tail -2
fi
if [ -d /mnt/data/projects/chap11/agent_math/models/agent_grpo_multitool ]; then
  $PY $C --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_multitool --tag grpo_mt \
    --queries multitool --out $OUT/traj_grpo_mt.json 2>&1 | tail -2
fi
if [ -d /mnt/data/projects/chap11/agent_math/models/agent_grpo_longchain ]; then
  $PY $C --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_longchain --tag grpo_lc \
    --queries longchain --out $OUT/traj_grpo_lc.json 2>&1 | tail -2
fi
if [ -d /mnt/data/projects/chap11/agent_math/models/agent_grpo_planning ]; then
  $PY $C --adapter /mnt/data/projects/chap11/agent_math/models/agent_grpo_planning --tag grpo_plan \
    --queries planning --out $OUT/traj_grpo_plan.json 2>&1 | tail -2
fi
echo TRAJ_DONE
