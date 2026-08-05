#!/bin/bash
# Launch a single experiment script detached: bash step137_launch_single.sh <script.sh> [tag]
set -u
SCRIPT=${1:?usage: step137_launch_single.sh <script.sh> [tag]}
TAG=${2:-single}
cd /mnt/data/scripts
setsid bash -c "nohup bash /mnt/data/scripts/$SCRIPT > /mnt/data/logs/${TAG}_run.log 2>&1 < /dev/null & echo \$! > /tmp/${TAG}_pid"
sleep 8
echo "pid: $(cat /tmp/${TAG}_pid 2>/dev/null)"
ps -p $(cat /tmp/${TAG}_pid 2>/dev/null) -o pid,stat,etime,cmd 2>/dev/null | tail -1
tail -n 5 /mnt/data/logs/${TAG}_run.log 2>/dev/null
