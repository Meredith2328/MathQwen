#!/bin/bash
echo "=== files.pythonhosted.org ==="
timeout 25 curl -s -o /dev/null -w '%{speed_download} B/s\n' -L 'https://files.pythonhosted.org/packages/transformers/transformers-5.14.1-py3-none-any.whl' 2>&1 | tail -1
echo "=== pypi.org simple ==="
timeout 25 curl -s -o /dev/null -w '%{speed_download} B/s\n' -L 'https://pypi.org/simple/transformers/' 2>&1 | tail -1
echo "=== hf-mirror small file ==="
timeout 25 curl -s -o /dev/null -w '%{speed_download} B/s\n' -L 'https://hf-mirror.com/Qwen/Qwen3-0.6B/resolve/main/config.json' 2>&1 | tail -1
echo "=== old box reachable? ==="
timeout 15 bash -c 'echo > /dev/tcp/36.103.177.241/22' 2>&1 && echo OLD_BOX_OPEN || echo OLD_BOX_CLOSED
