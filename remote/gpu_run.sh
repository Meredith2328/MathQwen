#!/bin/bash
# GPU scheduling wrapper: serialize training jobs across the two RTX 5090s.
# Usage:
#   bash gpu_run.sh all    "cmd..."   -> waits for BOTH GPUs, runs on CUDA_VISIBLE_DEVICES=0,1
#   bash gpu_run.sh any1   "cmd..."   -> waits for one free GPU, runs on it
#   bash gpu_run.sh gpu0   "cmd..."   -> waits for GPU 0
#   bash gpu_run.sh gpu1   "cmd..."   -> waits for GPU 1
set -e
MODE="$1"; shift
CMD="$1"
LOCKDIR=/mnt/data/locks
mkdir -p $LOCKDIR

lock_wait() {
  local fd=$1; local lock=$2
  eval "exec $fd>$lock"
  while ! flock -n $fd; do
    sleep 20
  done
}

lock_try() {
  local fd=$1; local lock=$2
  eval "exec $fd>$lock"
  flock -n $fd
}

case "$MODE" in
  all)
    lock_wait 9 $LOCKDIR/gpu_all.lock
    export CUDA_VISIBLE_DEVICES=0,1
    ;;
  any1)
    # try gpu0, else gpu1, else wait for gpu0
    if lock_try 8 $LOCKDIR/gpu0.lock; then
      export CUDA_VISIBLE_DEVICES=0
    elif lock_try 7 $LOCKDIR/gpu1.lock; then
      export CUDA_VISIBLE_DEVICES=1
    else
      while ! flock -n 8; do sleep 20; done
      export CUDA_VISIBLE_DEVICES=0
    fi
    ;;
  gpu0)
    lock_wait 8 $LOCKDIR/gpu0.lock
    export CUDA_VISIBLE_DEVICES=0
    ;;
  gpu1)
    lock_wait 7 $LOCKDIR/gpu1.lock
    export CUDA_VISIBLE_DEVICES=1
    ;;
esac

echo "[gpu_run $(date +%H:%M:%S)] acquired GPU(s) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[gpu_run] cmd: $CMD"
eval "$CMD"
RC=$?
echo "[gpu_run $(date +%H:%M:%S)] finished rc=$RC"
exit $RC
