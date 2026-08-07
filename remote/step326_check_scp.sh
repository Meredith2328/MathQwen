#!/bin/bash
which ssh scp sshpass 2>/dev/null
echo "--- apt mirror speed ---"
timeout 20 curl -s -o /dev/null -w '%{speed_download} B/s\n' -L 'http://mirrors.aliyun.com/ubuntu/dists/jammy/InRelease'
echo "--- sshpass installable? ---"
sudo -n true 2>/dev/null && echo sudo-nopass || echo sudo-needs-pass
