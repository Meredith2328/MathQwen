#!/bin/bash
# run_exp.sh <exp> <gpu_mode: all|any1> <launch: ds2|ds3|ds3off|ddp|single> -- <train_grpo.py args...>
# Samples GPU util, trains, summarizes GPU stats, evaluates, merges result JSON.
set -u
export HF_HOME=/mnt/data/hf_cache
export HF_DATASETS_CACHE=/mnt/data/hf_datasets
export HF_ENDPOINT=https://hf-mirror.com
export TRANSFORMERS_OFFLINE=0

ROOT=/mnt/data/projects/chap11/deepspeed
COMMON=/mnt/data/projects/chap11/common
RES=/mnt/data/projects/chap11/results/deepspeed
PY=/mnt/data/envs/ds/bin/python

EXP=$1; MODE=$2; LAUNCH=$3; shift 3
[ "$1" = "--" ] && shift
export EXP

mkdir -p "$ROOT/logs" "$RES"
cd "$ROOT"

# GPU sampling in background
nohup nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 5 \
  > "logs/${EXP}_gpu.csv" 2>/dev/null &
SMI_PID=$!

echo "=== run_exp $EXP $(date +%F_%T) mode=$MODE args: $* ===" | tee "logs/${EXP}.log"

case "$LAUNCH" in
  ds2)
    LAUNCH_CMD="accelerate launch --num_processes 2 --use_deepspeed \
      --deepspeed_config_file ds_zero2.json --mixed_precision bf16"
    GPUS=2
    ;;
  ds3)
    LAUNCH_CMD="accelerate launch --num_processes 2 --use_deepspeed \
      --deepspeed_config_file ds_zero3.json --mixed_precision bf16"
    GPUS=2
    ;;
  ds3off)
    LAUNCH_CMD="accelerate launch --num_processes 2 --use_deepspeed \
      --deepspeed_config_file ds_zero3_offload.json --mixed_precision bf16"
    GPUS=2
    ;;
  ds2fp16)
    LAUNCH_CMD="accelerate launch --num_processes 2 --use_deepspeed \
      --deepspeed_config_file ds_zero2_fp16.json --mixed_precision fp16"
    GPUS=2
    ;;
  ddp)
    LAUNCH_CMD="accelerate launch --num_processes 2 --mixed_precision bf16"
    GPUS=2
    ;;
  single)
    LAUNCH_CMD=""
    GPUS=1
    ;;
  *)
    echo "unknown launch mode: $LAUNCH" >&2
    exit 2
    ;;
esac

bash /mnt/data/scripts/gpu_run.sh "$MODE" \
  "$PY" $LAUNCH_CMD train_grpo.py --exp "$EXP" "$@" 2>&1 | tee -a "logs/${EXP}.log"
RC=${PIPESTATUS[0]}

sleep 3
kill "$SMI_PID" 2>/dev/null
wait "$SMI_PID" 2>/dev/null

echo "=== train rc=$RC ==="

# GPU stats
GPU_STATS="$ROOT/logs/${EXP}_gpu_stats.json"
"$PY" "$COMMON/gsm8k_eval.py" --help >/dev/null 2>&1
"$PY" "$COMMON/gpu_stats.py" "logs/${EXP}_gpu.csv" "$GPUS" > "$GPU_STATS" 2>/dev/null || true
cat "$GPU_STATS" 2>/dev/null || echo "{}" > "$GPU_STATS"

# Evaluate final model (adapter) with the unified eval script
if [ -f "$RES/${EXP}_train.json" ]; then
  ADAPTER=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('model_dir',''))" "$RES/${EXP}_train.json")
  BASE=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('base_model','/mnt/data/models/Qwen3-0.6B'))" "$RES/${EXP}_train.json")
  if [ -n "$ADAPTER" ] && [ -d "$ADAPTER" ]; then
    bash /mnt/data/scripts/gpu_run.sh any1 \
      "$PY" "$COMMON/gsm8k_eval.py" --model "$BASE" --adapter "$ADAPTER" \
      --n 500 --max-new-tokens 512 --out "$RES/${EXP}_eval.json" 2>&1 | tee -a "logs/${EXP}.log"
  else
    echo "no adapter dir, skipping eval"
  fi
else
  echo "train json missing, skipping eval"
fi

# Merge into final result JSON
"$PY" "$ROOT/merge_results.py" || true

echo "=== done $EXP rc=$RC ==="
exit $RC
