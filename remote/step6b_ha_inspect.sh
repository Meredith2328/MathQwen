#!/bin/bash
/mnt/data/miniconda3/bin/python - <<'PY'
import zipfile
z = zipfile.ZipFile('/tmp/ha-wheel/hello_agents-0.2.5-py3-none-any.whl')
for n in ['hello_agents/rl/utils.py', 'hello_agents/tools/builtin/rl_training_tool.py', 'hello_agents/rl/rewards.py']:
    print('='*100)
    print(n)
    print('='*100)
    txt = z.read(n).decode('utf-8', errors='replace')
    print(txt[:26000])
PY
