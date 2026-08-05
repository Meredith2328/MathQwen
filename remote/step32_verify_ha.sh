#!/bin/bash
source /mnt/data/scripts/env.sh
/mnt/data/envs/ha/bin/python - <<'PY'
import hello_agents, trl, transformers, torch
print("hello-agents import OK")
print("trl", trl.__version__)
print("transformers", transformers.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "cap", torch.cuda.get_device_capability())
PY
