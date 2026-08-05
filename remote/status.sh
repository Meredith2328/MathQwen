#!/bin/bash
# Overall status check
echo '=== GPUs ==='
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
echo '=== envs ==='
ls /mnt/data/envs 2>/dev/null
echo '=== ha ==='
/mnt/data/envs/ha/bin/python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())' 2>&1 | tail -1
/mnt/data/envs/ha/bin/pip show hello-agents 2>/dev/null | head -2 || echo 'hello-agents not installed yet'
echo '=== ds ==='
/mnt/data/envs/ds/bin/python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())' 2>&1 | tail -1
/mnt/data/envs/ds/bin/pip show trl deepspeed accelerate 2>/dev/null | grep -E '^(Name|Version)' || echo 'ds deps incomplete'
echo '=== megatron ==='
/mnt/data/envs/megatron/bin/python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())' 2>&1 | tail -1
/mnt/data/envs/megatron/bin/pip list 2>/dev/null | grep -iE '^(torch|megatron|flask-restful|uvloop|einops|datasets|evaluate|nemo-run)' | head
echo '=== verl env ==='
if [ -x /mnt/data/envs/verl/bin/python ]; then
  /mnt/data/envs/verl/bin/python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())' 2>&1 | tail -1
else
  echo 'verl env not created yet'
fi
echo '=== setup log tail ==='
tail -3 /mnt/data/logs/setup.log
echo '=== running pip/conda ==='
ps aux | grep -E 'pip install|conda' | grep -v grep | wc -l
echo '=== torch install markers ==='
for f in /mnt/data/logs/torch_*.done; do
  [ -f "$f" ] && echo "$(basename $f): rc=$(cat $f)"
done
