#!/bin/bash
source /mnt/data/scripts/env.sh
TR=/mnt/data/envs/ds/bin/torchrun
run() {
  local name=$1; shift
  echo "===== $name ====="
  env "$@" $TR --nproc-per-node=2 /mnt/data/scripts/step44_nccl_min.py 2>&1 | grep -E 'ok|Error|error|illegal|Duplicate' | head -6
}
run "fp32 default" TEST_MODE=fp32
run "fp32 PROTO=Simple" TEST_MODE=fp32 NCCL_PROTO=Simple
run "bf16 big" TEST_MODE=bf16
run "fp16 big" TEST_MODE=fp16
run "fp32 LAUNCH_BLOCKING" TEST_MODE=fp32 CUDA_LAUNCH_BLOCKING=1
