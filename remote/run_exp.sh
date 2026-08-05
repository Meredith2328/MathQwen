#!/bin/bash
# Generic experiment wrapper: GPU lock + nvidia-smi sampling + train + eval + result JSON.
# Usage:
#   bash run_exp.sh <track> <exp_name> <all|any1|gpu0|gpu1> \
#       "<train command (absolute paths)>" \
#       [eval_model_path] [eval_adapter_path] [extra_notes]
set -u
source /mnt/data/scripts/env.sh

TRACK=$1; EXP=$2; GPUMODE=$3; TRAIN_CMD=$4
EVAL_MODEL=${5:-}
EVAL_ADAPTER=${6:-}
NOTES=${7:-}

ROOT=/mnt/data/projects/chap11
RESULT_DIR=$ROOT/results/$TRACK
LOG_DIR=$ROOT/$TRACK/logs
mkdir -p "$RESULT_DIR" "$LOG_DIR"

START=$(date +%s)
LOG=$LOG_DIR/${EXP}.log
GPUCSV=$LOG_DIR/${EXP}_gpu.csv

echo "=== exp $EXP start $(date) ===" > "$LOG"
echo "cmd: $TRAIN_CMD" >> "$LOG"

# start GPU sampling
setsid nohup nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv -l 5 \
  > "$GPUCSV" 2>&1 < /dev/null &
GPUPID=$!

# run training under GPU lock
bash /mnt/data/scripts/gpu_run.sh "$GPUMODE" "$TRAIN_CMD" >> "$LOG" 2>&1
RC=$?
END=$(date +%s)

# stop sampling
kill "$GPUPID" 2>/dev/null
WALL=$((END - START))

# GPU stats
EVAL_PY=${EVAL_PY:-/mnt/data/envs/ha/bin/python}
GPU_STATS=$($EVAL_PY /mnt/data/projects/chap11/common/gpu_stats.py "$GPUCSV" 2>/dev/null || echo '{}')

# eval
EVAL_JSON="{}"
if [ -n "$EVAL_MODEL" ]; then
  EVAL_OUT=$RESULT_DIR/${EXP}_eval.json
  EVAL_N=${EVAL_N:-500}
  EVAL_ARGS="--model $EVAL_MODEL --n $EVAL_N --max-new-tokens 512 --out $EVAL_OUT"
  if [ -n "$EVAL_ADAPTER" ]; then EVAL_ARGS="$EVAL_ARGS --adapter $EVAL_ADAPTER"; fi
  $EVAL_PY /mnt/data/projects/chap11/common/gsm8k_eval.py $EVAL_ARGS >> "$LOG" 2>&1 || echo "eval failed" >> "$LOG"
  EVAL_JSON=$(cat "$EVAL_OUT" 2>/dev/null || echo '{}')
fi

# extract RESULT_JSON from log if present
RES=$(grep -o 'RESULT_JSON:.*' "$LOG" | tail -1 | sed 's/^RESULT_JSON://')
if [ -z "$RES" ]; then RES="{}"; fi

python3 - "$RESULT_DIR/${EXP}.json" "$RC" "$WALL" "$GPU_STATS" "$EVAL_JSON" "$RES" "$TRACK" "$EXP" "$LOG" "$NOTES" <<'PY'
import json, sys
out, rc, wall, gpu, ev, res, track, exp, log, notes = sys.argv[1:]
data = {
    "track": track,
    "experiment": exp,
    "status": "success" if rc == "0" else "failed",
    "exit_code": int(rc),
    "notes": notes,
    "log": log,
}
try: data["config"] = json.loads(res).get("config", {})
except Exception: pass
try:
    r = json.loads(res)
    data["train"] = {k: v for k, v in r.items() if k not in ("config",)}
except Exception: pass
try: data["gpu"] = json.loads(gpu)
except Exception: pass
try:
    e = json.loads(ev)
    data["metrics"] = {
        "eval_accuracy": e.get("accuracy"),
        "eval_avg_reward": e.get("avg_reward"),
        "eval_avg_response_length": e.get("avg_response_length"),
        "eval_num_samples": e.get("num_samples"),
    }
    data["eval_json"] = ev
except Exception: pass
data["wall_time_s"] = int(wall)
with open(out, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
print("wrote", out)
PY

echo "=== exp $EXP end rc=$RC wall=${WALL}s $(date) ===" >> "$LOG"
echo "=== exp $EXP done rc=$RC wall=${WALL}s ==="
