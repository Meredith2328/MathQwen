#!/bin/bash
set -e
# accept conda TOS
/mnt/data/miniconda3/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
/mnt/data/miniconda3/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true
# remove broken clones (empty working trees)
rm -rf /mnt/data/projects/Megatron-LM
rm -rf /mnt/data/projects/Megatron-Bridge
# restart setup in background, detached so SSH disconnects do not kill it
setsid nohup bash /mnt/data/scripts/remote_setup.sh > /dev/null 2>&1 < /dev/null &
echo "setup restarted, pid $!"
