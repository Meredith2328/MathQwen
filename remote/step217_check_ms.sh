#!/bin/bash
/mnt/data/envs/ds/bin/python -c 'import modelscope; print("modelscope", modelscope.__version__)' 2>&1 | tail -1
echo "=== probe ==="
/mnt/data/envs/ds/bin/python - <<'PY'
from modelscope.hub.api import HubApi
api = HubApi()
for repo in ["Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4", "Qwen/Qwen2.5-72B-Instruct"]:
    try:
        info = api.get_model(repo)
        print(repo, "OK")
    except Exception as e:
        print(repo, "ERR", str(e)[:120])
PY
