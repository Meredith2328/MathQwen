#!/bin/bash
set -u
echo "=== install modelscope ==="
/mnt/data/envs/ds/bin/pip install -q modelscope 2>&1 | tail -1
/mnt/data/envs/ds/bin/python -c "import modelscope; print('modelscope', modelscope.__version__)"
echo "=== probe repos ==="
/mnt/data/envs/ds/bin/python - <<'PY'
from modelscope.hub.api import HubApi
api = HubApi()
for repo in ["Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4",
             "unsloth/Qwen2.5-72B-Instruct-bnb-4bit",
             "Qwen/Qwen2.5-72B-Instruct"]:
    try:
        info = api.get_model(repo)
        print(repo, "OK", info.get("Downloads") if hasattr(info, "get") else info)
    except Exception as e:
        print(repo, "ERR", str(e)[:150])
PY
