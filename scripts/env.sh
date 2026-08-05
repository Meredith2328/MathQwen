#!/bin/bash
# Unified environment for the chap11 experiment package (2x RTX 5090, /mnt/data).
export ROOT=/mnt/data/projects/chap11
export DATA_ROOT=/mnt/data
export MODELS_DIR=/mnt/data/models
export DATASETS_DIR=/mnt/data/datasets
export HF_HOME=/mnt/data/hf_cache
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_DEBUG=WARN
export NCCL_P2P_NET_CHUNKSIZE=2097152

# Per-framework python envs (created during setup; adjust to your installation)
export HA_PY=${HA_PY:-/mnt/data/envs/ha/bin/python}
export DS_PY=${DS_PY:-/mnt/data/envs/ds/bin/python}
export MEG_PY=${MEG_PY:-/mnt/data/envs/megatron/bin/python}
export VERL_PY=${VERL_PY:-/mnt/data/envs/verl/bin/python}

# wandb (set WANDB_API_KEY before running if you want syncing)
export WANDB_ENTITY=${WANDB_ENTITY:-10pi-fudan-university-school-of-management}
export WANDB_PROJECT=${WANDB_PROJECT:-agenticrl}
