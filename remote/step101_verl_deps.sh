#!/bin/bash
set -e
echo "=== step101 verl extra deps $(date) ==="
/mnt/data/envs/verl/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "TransferQueue==0.1.8" uvicorn fastapi latex2sympy2_extended math_verify 2>&1 | tail -2
/mnt/data/envs/verl/bin/python - <<'PY'
import transfer_queue
print("transfer_queue OK")
import math_verify
print("math_verify OK")
PY
echo "=== done $(date) ==="
