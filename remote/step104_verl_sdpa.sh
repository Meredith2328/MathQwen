#!/bin/bash
set -e
echo "=== patch verl to sdpa $(date) ==="
sed -i 's/attn_implementation="flash_attention_2"/attn_implementation="sdpa"/g' /mnt/data/projects/verl/verl/utils/model.py
sed -i 's/attn_implementation: str = "flash_attention_2"/attn_implementation: str = "sdpa"/' /mnt/data/projects/verl/verl/workers/config/engine.py
grep -n 'attn_implementation' /mnt/data/projects/verl/verl/utils/model.py | head
grep -n 'attn_implementation: str' /mnt/data/projects/verl/verl/workers/config/engine.py
echo "=== done $(date) ==="
