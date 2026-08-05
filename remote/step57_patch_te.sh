#!/bin/bash
set -e
FILE=/mnt/data/projects/Megatron-Bridge/src/megatron/bridge/peft/lora_layers.py
/mnt/data/miniconda3/bin/python - "$FILE" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
s = s.replace(
    "import math\nfrom typing import Any, Literal, Optional, Tuple\n",
    "from __future__ import annotations\n\nimport math\nfrom typing import Any, Literal, Optional, Tuple\n",
)
s = s.replace(
    "import transformer_engine.pytorch as te\n",
    "try:\n    import transformer_engine.pytorch as te\nexcept ImportError:\n    te = None  # patched: TE optional on sm_120 for conversion-only use\n",
)
open(p, "w").write(s)
print("patched lora_layers.py")
PY
/mnt/data/envs/megatron/bin/python - <<'PY'
from megatron.bridge import AutoBridge
print("AutoBridge OK")
bridge = AutoBridge.from_hf_pretrained("/mnt/data/models/Qwen3-0.6B")
print("bridge created for Qwen3-0.6B")
PY
