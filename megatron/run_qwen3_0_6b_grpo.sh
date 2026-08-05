#!/bin/bash
# Megatron-LM native GRPO on Qwen3-0.6B, GSM8K, 2x RTX 5090.
# Knobs (ablation): G, PROMPTS_PER_STEP, KL_BETA, LR, CLAMP_LO, CLAMP_HI,
#   ITERATIONS, EXIT_INTERVAL, TRANSFORMER_IMPL, ATTENTION_BACKEND, CUDA_GRAPH,
#   MAX_SEQ, INF_MAX_REQS, BUFFER_GB, GLOBAL_BATCH, MICRO_BATCH, SAVE_DIR
set -euo pipefail

export PATH=/mnt/data/envs/megatron/bin:/mnt/data/miniconda3/bin:$PATH
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_DEBUG=WARN
export NCCL_P2P_NET_CHUNKSIZE=2097152
export HF_HOME=/mnt/data/hf_cache

MLM=/mnt/data/projects/Megatron-LM
BASE_CKPT=/mnt/data/projects/chap11/megatron/ckpt/qwen3_0_6b_mcore
TOKENIZER=/mnt/data/models/Qwen3-0.6B

G=${G:-8}
PROMPTS_PER_STEP=${PROMPTS_PER_STEP:-64}
KL_BETA=${KL_BETA:-0.001}
LR=${LR:-1e-6}
CLAMP_LO=${CLAMP_LO:-0.2}
CLAMP_HI=${CLAMP_HI:-0.28}
ITERATIONS=${ITERATIONS:-1}
EXIT_INTERVAL=${EXIT_INTERVAL:-24}
GLOBAL_BATCH=${GLOBAL_BATCH:-64}
MICRO_BATCH=${MICRO_BATCH:-1}
MAX_SEQ=${MAX_SEQ:-1024}
INF_MAX_REQS=${INF_MAX_REQS:-64}
BUFFER_GB=${BUFFER_GB:-4}
SAVE_INTERVAL=${SAVE_INTERVAL:-8}
TRANSFORMER_IMPL=${TRANSFORMER_IMPL:-local}
ATTENTION_BACKEND=${ATTENTION_BACKEND:-flash}
CUDA_GRAPH=${CUDA_GRAPH:-false}
SEED=${SEED:-42}
EXP_NAME=${EXP_NAME:-megatron_grpo_canonical}

LOG_DIR=/mnt/data/projects/chap11/megatron/logs/$EXP_NAME
CKPT_DIR=/mnt/data/projects/chap11/megatron/ckpt/$EXP_NAME
DATA_CACHE=/mnt/data/projects/chap11/megatron/data_cache/$EXP_NAME
TB_DIR=/mnt/data/projects/chap11/megatron/tb/$EXP_NAME
mkdir -p "$LOG_DIR" "$CKPT_DIR" "$DATA_CACHE" "$TB_DIR"

EXTRA_ARGS=()
if [ "$CUDA_GRAPH" = "true" ]; then
  EXTRA_ARGS+=(--cuda-graph-impl local --rl-persist-cuda-graphs)
fi

cd "$MLM"
torchrun --nproc-per-node=2 --nnodes=1 train_rl.py \
  --mock-data \
  --use-mcore-models \
  --transformer-impl "$TRANSFORMER_IMPL" \
  --attention-backend "$ATTENTION_BACKEND" \
  --bf16 \
  --tensor-model-parallel-size 1 \
  --pipeline-model-parallel-size 1 \
  --data-parallel-random-init \
  --micro-batch-size "$MICRO_BATCH" \
  --global-batch-size "$GLOBAL_BATCH" \
  --grpo-group-size "$G" \
  --grpo-prompts-per-step "$PROMPTS_PER_STEP" \
  --grpo-iterations "$ITERATIONS" \
  --grpo-kl-beta "$KL_BETA" \
  --grpo-clamp-eps-lower "$CLAMP_LO" \
  --grpo-clamp-eps-upper "$CLAMP_HI" \
  --langrl-env-config /mnt/data/projects/chap11/megatron/gsm8k.yaml \
  --pretrained-checkpoint "$BASE_CKPT" \
  --seq-length "$MAX_SEQ" \
  --inference-max-seq-length "$MAX_SEQ" \
  --inference-max-requests "$INF_MAX_REQS" \
  --inference-dynamic-batching-buffer-size-gb "$BUFFER_GB" \
  --inference-dynamic-batching-num-cuda-graphs 1 \
  --num-layers 28 \
  --hidden-size 1024 \
  --ffn-hidden-size 3072 \
  --num-attention-heads 16 \
  --kv-channels 128 \
  --group-query-attention \
  --num-query-groups 8 \
  --max-position-embeddings 40960 \
  --vocab-size 151936 \
  --make-vocab-size-divisible-by 128 \
  --normalization RMSNorm \
  --norm-epsilon 1e-6 \
  --qk-layernorm \
  --position-embedding-type rope \
  --rotary-percent 1.0 \
  --rotary-base 1000000 \
  --use-rotary-position-embeddings \
  --swiglu \
  --disable-bias-linear \
  --attention-dropout 0.0 \
  --hidden-dropout 0.0 \
  --no-masked-softmax-fusion \
  --no-rope-fusion \
  --no-persist-layer-norm \
  --no-gradient-accumulation-fusion \
  --no-bias-swiglu-fusion \
  --no-bias-dropout-fusion \
  --attention-softmax-in-fp32 \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model "$TOKENIZER" \
  --ckpt-format torch_dist \
  --optimizer adam \
  --adam-beta1 0.9 \
  --adam-beta2 0.95 \
  --adam-eps 1e-8 \
  --lr "$LR" \
  --min-lr 1e-7 \
  --lr-warmup-samples 0 \
  --clip-grad 1.0 \
  --weight-decay 0.0 \
  --recompute-granularity selective \
  --recompute-activations \
  --recompute-modules core_attn \
  --use-distributed-optimizer \
  --perform-rl-step \
  --train-samples "${TRAIN_SAMPLES:-1000000}" \
  --exit-interval "$EXIT_INTERVAL" \
  --eval-interval "$EXIT_INTERVAL" \
  --rl-prompts-per-eval 32 \
  --log-interval 1 \
  --tensorboard-log-interval 1 \
  --tensorboard-dir "$TB_DIR" \
  --data-cache-path "$DATA_CACHE" \
  --save "$CKPT_DIR" \
  --load "$CKPT_DIR" \
  --save-interval "$SAVE_INTERVAL" \
  --finetune \
  --seed "$SEED" \
  --timing-log-level 1 \
  --log-timers-to-tensorboard \
  --calculate-per-token-loss \
  --accumulate-allreduce-grads-in-fp32 \
  --distributed-timeout-minutes 60 \
  ${EXTRA_ARGS[@]} \
  "$@"
