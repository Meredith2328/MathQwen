#!/bin/bash
ls /mnt/data/envs/ds/lib/python3.10/site-packages/trl/skills/ 2>/dev/null | head
echo "--- grpo tools refs ---"
grep -n 'tools' /mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py | head -15
echo "--- trl agent exports ---"
/mnt/data/envs/ds/bin/python - <<'PY'
import trl
print([x for x in dir(trl) if "gent" in x.lower() or "ool" in x.lower() or "skill" in x.lower()])
PY
