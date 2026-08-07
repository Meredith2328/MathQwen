#!/bin/bash
set -u
sudo apt-get install -y -q sshpass > /tmp/apt_sshpass.log 2>&1
which sshpass
setsid bash -c 'nohup sshpass -p "${REMOTE_PASSWORD}" scp -o StrictHostKeyChecking=no ubuntu@36.103.177.241:/tmp/ds_env.tar.gz /mnt/data/ds_env.tar.gz > /mnt/data/scp_env.log 2>&1 < /dev/null & echo $! > /tmp/scp_pid'
sleep 5
echo "scp pid: $(cat /tmp/scp_pid 2>/dev/null)"
