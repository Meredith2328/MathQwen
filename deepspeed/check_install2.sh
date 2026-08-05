#!/bin/bash
echo "=== all step9/setup procs ==="
ps -ef | grep -E 'step9|remote_setup|envs/(ds|ha)/bin' | grep -v grep
echo "=== setup2.log ==="
cat /mnt/data/logs/setup2.log
echo "=== setup.log ==="
tail -5 /mnt/data/logs/setup.log
echo "=== oom? ==="
dmesg 2>/dev/null | tail -8
echo "=== ds site-packages ==="
ls /mnt/data/envs/ds/lib/python3.10/site-packages
