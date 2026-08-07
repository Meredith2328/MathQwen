#!/bin/bash
/mnt/data/envs/ds/bin/python -c 'import jmespath; print("jmespath", jmespath.__version__)' 2>&1 | tail -1
grep -rn 'tools=' /mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py | head -3
echo "--- transformers tool chat check ---"
/mnt/data/envs/ds/bin/python - <<'PY'
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/mnt/data/models/Qwen3-0.6B", trust_remote_code=True)
print("supports tool calling:", getattr(tok, "supports_tool_calling", None))
PY
