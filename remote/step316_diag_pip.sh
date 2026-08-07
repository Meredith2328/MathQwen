#!/bin/bash
echo "=== pip procs ==="
ps aux | grep 'pip install' | grep -v grep | head -3
echo "=== try aliyun pypi: typing_extensions ==="
timeout 90 /mnt/data/envs/ds/bin/python -m pip install -q -i https://mirrors.aliyun.com/pypi/simple/ typing_extensions 2>&1 | tail -3
/mnt/data/envs/ds/bin/python -c 'import typing_extensions; print("typing_extensions", typing_extensions.__version__)' 2>&1 | tail -1
