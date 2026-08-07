#!/bin/bash
echo "=== deps log ==="
tail -n 2 /mnt/data/logs_setup_deps.log 2>/dev/null
echo "=== model log ==="
tail -c 200 /mnt/data/logs_setup_model.log 2>/dev/null | tr '\r' '\n' | tail -2
du -sh /mnt/data/models/Qwen3-0.6B 2>/dev/null
echo "=== env check ==="
/mnt/data/envs/ds/bin/python -c 'import torch, transformers; print(torch.__version__, transformers.__version__)' 2>&1 | tail -1
