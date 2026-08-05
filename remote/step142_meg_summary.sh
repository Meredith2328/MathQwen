#!/bin/bash
for f in /mnt/data/projects/chap11/results/megatron/meg_*.json; do
  echo "---- $f"
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); m=d.get("metrics",{}); print("status:", d.get("status"), "acc:", m.get("eval_accuracy"), "wall:", d.get("wall_time_s"), "rc:", d.get("exit_code"), "gpu_avg:", (d.get("gpu",{}) or {}).get("gpu0_util_avg"))' "$f"
done
echo "=== eval files ==="
ls -la /mnt/data/projects/chap11/results/megatron/*eval*.json 2>/dev/null
echo "=== step108 procs ==="
ps aux | grep -E 'step108|train_rl' | grep -v grep | head -4
