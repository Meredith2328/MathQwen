#!/bin/bash
set -e
mkdir -p /tmp/ha-wheel
cd /tmp/ha-wheel
/mnt/data/miniconda3/bin/pip download hello-agents==0.2.5 --no-deps -d /tmp/ha-wheel -i https://pypi.tuna.tsinghua.edu.cn/simple -q
ls -la /tmp/ha-wheel
/mnt/data/miniconda3/bin/python - <<'PY'
import zipfile
z = zipfile.ZipFile('/tmp/ha-wheel/hello_agents-0.2.5-py3-none-any.whl')
for n in z.namelist():
    if 'rl' in n or 'tools' in n:
        print(n)
PY
