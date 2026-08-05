#!/bin/bash
set -e
echo "=== step28 wandb setup $(date) ==="
export PATH=/mnt/data/miniconda3/bin:$PATH

cat > /mnt/data/scripts/env.sh <<'EOF'
export WANDB_API_KEY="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"
export WANDB_ENTITY="10pi-fudan-university-school-of-management"
export WANDB_PROJECT="agenticrl"
export WANDB_MODE="online"
export HF_HOME=/mnt/data/hf_cache
export HF_DATASETS_CACHE=/mnt/data/hf_datasets
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EOF
chmod 600 /mnt/data/scripts/env.sh
echo "env.sh written"

# wandb login (writes ~/.netrc)
/mnt/data/miniconda3/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple wandb 2>&1 | tail -1
/mnt/data/miniconda3/bin/wandb login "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" 2>&1 | tail -2
echo "wandb login done"

echo '--- chunk download progress ---'
ls -la /mnt/data/wheels/*chunk* 2>/dev/null | head
tail -2 /tmp/chunk310.log
tail -2 /tmp/chunk312.log
