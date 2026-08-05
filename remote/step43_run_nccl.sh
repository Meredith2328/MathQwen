#!/bin/bash
source /mnt/data/scripts/env.sh
cd /mnt/data/projects/chap11/deepspeed
TR=/mnt/data/envs/ds/bin/torchrun
echo "--- with NCCL_P2P_DISABLE=1 ---"
$TR --nproc-per-node=2 /mnt/data/scripts/step43_nccl_test.py 2>&1 | tail -8
echo "--- with default P2P ---"
unset NCCL_P2P_DISABLE
$TR --nproc-per-node=2 /mnt/data/scripts/step43_nccl_test.py 2>&1 | tail -8
