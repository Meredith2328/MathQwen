#!/bin/bash
echo "=== pip procs ==="
ps aux | grep 'pip install' | grep -v grep | head -2
echo "=== installed core ==="
/mnt/data/envs/ds/bin/python -c 'import transformers, trl, peft, accelerate; print(transformers.__version__, trl.__version__, peft.__version__)' 2>&1 | tail -1
echo "=== aliyun pypi speed (transformers wheel 15s) ==="
timeout 40 curl -s -o /dev/null -w '%{speed_download} B/s\n' -L 'https://mirrors.aliyun.com/pypi/simple/transformers/transformers-5.14.1-py3-none-any.whl'
