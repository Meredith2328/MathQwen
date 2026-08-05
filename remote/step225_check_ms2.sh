#!/bin/bash
ps -p $(cat /tmp/ms_pid 2>/dev/null) -o pid,stat,etime 2>/dev/null | tail -1
/mnt/data/envs/ds/bin/python -c 'import modelscope; print("modelscope", modelscope.__version__)' 2>&1 | tail -1
tail -n 2 /mnt/data/logs/ms_install.log 2>/dev/null
