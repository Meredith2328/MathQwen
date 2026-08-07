#!/bin/bash
set -u
cd /mnt/data/projects/chap11
mkdir -p logs
setsid bash -c 'nohup bash /mnt/data/scripts/step431_collect_all_trajectories.sh \
  > /mnt/data/projects/chap11/logs/traj.log 2>&1 < /dev/null & echo $! > /tmp/traj_pid'
sleep 5
echo "pid: $(cat /tmp/traj_pid 2>/dev/null)"
