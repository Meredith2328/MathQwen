#!/bin/bash
# ============================================================================
# End-to-end pipeline for Chapter 11 Agentic-RL (GSM8K GRPO, 4 frameworks).
#
#   bash run_all.sh [stage]
#     stages: data | original | deepspeed | megatron | verl | eval | aggregate
#     (no arg = run all stages in order; each stage is idempotent)
#
# Runs serially with GPU locks (gpu_run.sh), so experiments never interfere.
# All results land in $ROOT/results/<track>/*.json and <track>/logs/*.log.
# ============================================================================
set -u
source "$(dirname "$0")/env.sh"
mkdir -p "$ROOT"/{results,original,deepspeed,megatron,verl,common,logs}

STAGE=${1:-all}

stage_data() {
  echo "[data] ensuring GSM8K cache + Qwen3-0.6B"
  # original/verl: HF datasets/tokenizer cache (offline OK once cached)
  # verl parquet:
  "$VERL_PY" "$ROOT/scripts/verl_prep_gsm8k.py" 2>/dev/null || true
}

stage_original() {
  echo "[original] quick test + full pipeline"
  bash "$ROOT/scripts/step33_quicktest.sh"
  bash "$ROOT/scripts/step34_pipeline.sh"
}

stage_deepspeed() {
  echo "[deepspeed] canonical + ablations (ZeRO-2, serial)"
  bash "$ROOT/scripts/step47_ds_baseline.sh"
  bash "$ROOT/scripts/step75_ds_ablations.sh"
  bash "$ROOT/scripts/step86_ds_ablations2.sh"
}

stage_megatron() {
  echo "[megatron] HF->Megatron convert, canonical + ablations (unified reward), export+eval"
  # convert once (idempotent):
  # bash "$ROOT/scripts/step58_convert.sh"
  bash "$ROOT/scripts/step90_megatron_canonical.sh"
  bash "$ROOT/scripts/step160_meg2_full.sh"
}

stage_verl() {
  echo "[verl] canonical + ablations + references (FSDP + vLLM)"
  bash "$ROOT/scripts/step88_verl_canonical.sh" 2>/dev/null || true
  bash "$ROOT/scripts/step94_verl_ablations.sh"
  bash "$ROOT/scripts/step129_verl_canonical200.sh"
  bash "$ROOT/scripts/step134_verl_fastref.sh"
}

stage_eval() {
  echo "[eval] unified GSM8K eval already runs inside run_exp.sh; re-run for any missing:"
  for t in original deepspeed megatron verl; do
    for j in "$ROOT"/results/$t/*_eval.json; do
      [ -f "$j" ] || echo "  missing eval: $j"
    done
  done
}

stage_aggregate() {
  echo "[aggregate] merge evals + build summary.json"
  python3 "$ROOT/scripts/step92_aggregate.py" 2>/dev/null || true
  python3 "$ROOT/common/aggregate.py"
}

case "$STAGE" in
  all)     stage_data; stage_original; stage_deepspeed; stage_megatron; stage_verl; stage_eval; stage_aggregate ;;
  data)        stage_data ;;
  original)    stage_original ;;
  deepspeed)   stage_deepspeed ;;
  megatron)    stage_megatron ;;
  verl)        stage_verl ;;
  eval)        stage_eval ;;
  aggregate)   stage_aggregate ;;
  *) echo "unknown stage: $STAGE"; exit 1 ;;
esac
echo "=== pipeline $STAGE done $(date) ==="
