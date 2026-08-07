#!/bin/bash
echo "=== old box aliyun pypi speed ==="
timeout 30 curl -s -o /dev/null -w '%{speed_download} B/s\n' -L 'https://mirrors.aliyun.com/pypi/simple/transformers/transformers-5.14.1-py3-none-any.whl'
echo "=== old box tuna pypi speed ==="
timeout 30 curl -s -o /dev/null -w '%{speed_download} B/s\n' -L 'https://pypi.tuna.tsinghua.edu.cn/simple/transformers/transformers-5.14.1-py3-none-any.whl'
echo "=== old box pip cache size ==="
du -sh /home/ubuntu/.cache/pip 2>/dev/null
