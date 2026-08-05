#!/bin/bash
set -e
echo "=== megatron results ==="
ls -la /mnt/data/projects/chap11/results/megatron/ 2>/dev/null || true
echo "=== deepspeed results ==="
ls -la /mnt/data/projects/chap11/results/deepspeed/ 2>/dev/null || true
echo "=== verl results ==="
ls -la /mnt/data/projects/chap11/results/verl/ 2>/dev/null || true
echo "=== megatron json summary ==="
for f in /mnt/data/projects/chap11/results/megatron/*.json; do
  echo "---- $f"
  F="$f" python3 - <<'PY'
import json, os
p = os.environ["F"]
try:
    d = json.load(open(p))
    skip = {"samples", "details", "per_question"}
    out = {k: d[k] for k in d if k not in skip}
    print(json.dumps(out, indent=1)[:1500])
except Exception as e:
    print("ERR", e)
PY
done
echo "=== deepspeed json summary ==="
for f in /mnt/data/projects/chap11/results/deepspeed/*.json; do
  echo "---- $f"
  F="$f" python3 - <<'PY'
import json, os
p = os.environ["F"]
try:
    d = json.load(open(p))
    skip = {"samples", "details", "per_question"}
    out = {k: d[k] for k in d if k not in skip}
    print(json.dumps(out, indent=1)[:1200])
except Exception as e:
    print("ERR", e)
PY
done
echo "=== verl json summary ==="
for f in /mnt/data/projects/chap11/results/verl/*.json; do
  echo "---- $f"
  F="$f" python3 - <<'PY'
import json, os
p = os.environ["F"]
try:
    d = json.load(open(p))
    skip = {"samples", "details", "per_question"}
    out = {k: d[k] for k in d if k not in skip}
    print(json.dumps(out, indent=1)[:1500])
except Exception as e:
    print("ERR", e)
PY
done
