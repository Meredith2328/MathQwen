#!/bin/bash
# Eval GRPO adapter on the full test set (2 shards).
set -u
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/data/projects/chap11
LOG=/mnt/data/projects/chap11/logs
setsid bash -c "nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step501_ma_eval.py \
  --model /mnt/data/models/Qwen3-0.6B \
  --adapter /mnt/data/projects/chap11/ma_bench/models/ma_grpo \
  --data /mnt/data/projects/chap11/ma_bench/data/test.jsonl \
  --tools /mnt/data/projects/chap11/ma_bench/data/tools_test.json \
  --out /mnt/data/projects/chap11/ma_bench/results/grpo_test_shard0.json \
  --n 60 --offset 0 --device cuda:0 --max-rounds 16 --max-new 512 \
  > $LOG/grpo_eval0.log 2>&1 < /dev/null & echo \$! > /tmp/grpo_eval0_pid"
setsid bash -c "nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step501_ma_eval.py \
  --model /mnt/data/models/Qwen3-0.6B \
  --adapter /mnt/data/projects/chap11/ma_bench/models/ma_grpo \
  --data /mnt/data/projects/chap11/ma_bench/data/test.jsonl \
  --tools /mnt/data/projects/chap11/ma_bench/data/tools_test.json \
  --out /mnt/data/projects/chap11/ma_bench/results/grpo_test_shard1.json \
  --n 60 --offset 60 --device cuda:1 --max-rounds 16 --max-new 512 \
  > $LOG/grpo_eval1.log 2>&1 < /dev/null & echo \$! > /tmp/grpo_eval1_pid"
sleep 3
echo "grpo eval pids: $(cat /tmp/grpo_eval0_pid) $(cat /tmp/grpo_eval1_pid)"
