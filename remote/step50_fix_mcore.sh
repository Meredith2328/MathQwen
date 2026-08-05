#!/bin/bash
set -e
echo "=== step50 fix megatron-core $(date) ==="
PY=/mnt/data/envs/megatron/bin/python
PIP=/mnt/data/envs/megatron/bin/pip
$PIP uninstall -y megatron-core 2>&1 | tail -1
$PIP install -e /mnt/data/projects/Megatron-LM 2>&1 | tail -3
echo "--- verify ---"
$PY - <<'PY'
import megatron
print("megatron from:", megatron.__file__)
from megatron.core.process_groups_config import ProcessGroupCollection
print("ProcessGroupCollection OK")
from megatron.bridge import AutoBridge
print("AutoBridge OK")
PY
echo "=== step50 done $(date) ==="
