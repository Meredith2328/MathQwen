#!/bin/bash
# Generate MultiApp-Agent data + selfcheck (train 468 / test 120).
set -u
export HF_HUB_OFFLINE=1
mkdir -p /mnt/data/projects/chap11/ma_bench/{data,models,results,logs}
cd /mnt/data/projects/chap11
/mnt/data/envs/ds/bin/python /mnt/data/scripts/step500_ma_bench.py \
  --out /mnt/data/projects/chap11/ma_bench/data --n-train 32 --n-test 20 --seed 42
echo MA_DATA_OK
