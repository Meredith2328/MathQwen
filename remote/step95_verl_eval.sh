#!/bin/bash
# Evaluate the latest verl checkpoint (HF format) with the unified GSM8K eval.
set -e
source /mnt/data/scripts/env.sh
export HF_HUB_OFFLINE=1
EXP=${1:-qwen3_0_6b_grpo_canonical}
CKPT_ROOT=/mnt/data/projects/chap11/verl/ckpt/$EXP
echo "=== verl eval $EXP $(date) ==="
ACTOR=$(find "$CKPT_ROOT" -maxdepth 2 -type d -name actor | sort | tail -1)
echo "actor: $ACTOR"
if [ -z "$ACTOR" ] || [ ! -d "$ACTOR" ]; then
  echo "no actor checkpoint for $EXP, skip eval"
  exit 0
fi
MODEL="$ACTOR"
if [ -d "$ACTOR/huggingface" ]; then
  HF_DIR="$ACTOR/huggingface"
  if ls "$HF_DIR"/pytorch_model.bin "$HF_DIR"/model.safetensors >/dev/null 2>&1; then
    MODEL="$HF_DIR"
  else
    # FSDP shards only: consolidate DTensor shards -> HF pytorch_model.bin
    EXPORT_DIR=/mnt/data/projects/chap11/verl/hf_export/$EXP
    echo "consolidating FSDP shards -> $EXPORT_DIR"
    /mnt/data/envs/verl/bin/python /mnt/data/scripts/step112_consolidate_fsdp.py \
      "$ACTOR" "$EXPORT_DIR"
    MODEL="$EXPORT_DIR"
  fi
fi
echo "eval model: $MODEL"
/mnt/data/envs/verl/bin/python /mnt/data/projects/chap11/common/gsm8k_eval.py \
  --model "$MODEL" --tokenizer /mnt/data/models/Qwen3-0.6B --n "${EVAL_N:-500}" --max-new-tokens 512 \
  --out /mnt/data/projects/chap11/results/verl/${EXP}_eval.json
RESULT_JSON=/mnt/data/projects/chap11/results/verl/${EXP}.json
if [ -f "$RESULT_JSON" ]; then
  EVAL_OUT=/mnt/data/projects/chap11/results/verl/${EXP}_eval.json
  python3 - "$RESULT_JSON" "$EVAL_OUT" <<'PY'
import json, sys
rp, ep = sys.argv[1:]
r = json.load(open(rp))
e = json.load(open(ep))
r["metrics"] = {
    "eval_accuracy": e.get("accuracy"),
    "eval_avg_reward": e.get("avg_reward"),
    "eval_avg_response_length": e.get("avg_response_length"),
    "eval_num_samples": e.get("num_samples"),
}
r["eval_json"] = json.dumps(e, ensure_ascii=False)
json.dump(r, open(rp, "w"), ensure_ascii=False, indent=2)
print("merged eval into", rp)
PY
fi
echo "=== eval done $(date) ==="
