#!/bin/bash
# Eval an arbitrary GRPO checkpoint adapter on the full test set (2 shards).
set -u
ADAPTER=${1:-/mnt/data/projects/chap11/ma_bench/models/ma_grpo/checkpoint-30}
TAG=${2:-ckpt30}
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mnt/data/projects/chap11
LOG=/mnt/data/projects/chap11/logs
setsid bash -c "nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step501_ma_eval.py \
  --model /mnt/data/models/Qwen3-0.6B \
  --adapter $ADAPTER \
  --data /mnt/data/projects/chap11/ma_bench/data/test.jsonl \
  --tools /mnt/data/projects/chap11/ma_bench/data/tools_test.json \
  --out /mnt/data/projects/chap11/ma_bench/results/${TAG}_test_shard0.json \
  --n 60 --offset 0 --device cuda:0 --max-rounds 16 --max-new 512 \
  > $LOG/${TAG}_eval0.log 2>&1 < /dev/null & echo \$! > /tmp/${TAG}_eval0_pid"
setsid bash -c "nohup /mnt/data/envs/ds/bin/python /mnt/data/scripts/step501_ma_eval.py \
  --model /mnt/data/models/Qwen3-0.6B \
  --adapter $ADAPTER \
  --data /mnt/data/projects/chap11/ma_bench/data/test.jsonl \
  --tools /mnt/data/projects/chap11/ma_bench/data/tools_test.json \
  --out /mnt/data/projects/chap11/ma_bench/results/${TAG}_test_shard1.json \
  --n 60 --offset 60 --device cuda:1 --max-rounds 16 --max-new 512 \
  > $LOG/${TAG}_eval1.log 2>&1 < /dev/null & echo \$! > /tmp/${TAG}_eval1_pid"
sleep 3
echo "eval pids: $(cat /tmp/${TAG}_eval0_pid) $(cat /tmp/${TAG}_eval1_pid)"
