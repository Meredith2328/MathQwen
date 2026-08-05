#!/bin/bash
set -u
cd /mnt/data/scripts
setsid bash -c 'nohup /mnt/data/envs/ds/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple modelscope > /mnt/data/logs/ms_install.log 2>&1 < /dev/null & echo $! > /tmp/ms_pid'
sleep 5
echo "pid: $(cat /tmp/ms_pid 2>/dev/null)"
