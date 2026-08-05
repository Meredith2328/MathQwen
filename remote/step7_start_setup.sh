#!/bin/bash
set -e
cd /mnt/data/projects
tar -xzf megatron-bridge.tar.gz
rm -f megatron-bridge.tar.gz
ls -d /mnt/data/projects/Megatron-Bridge && find /mnt/data/projects/Megatron-Bridge -maxdepth 1 | wc -l
# start setup detached
setsid nohup bash /mnt/data/scripts/remote_setup.sh > /dev/null 2>&1 < /dev/null &
echo "setup pid: $!"
sleep 3
echo "--- procs ---"
ps aux | grep -E 'remote_setup|conda|pip' | grep -v grep | head -5
echo "--- log tail ---"
tail -3 /mnt/data/logs/setup.log
