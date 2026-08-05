#!/bin/bash
for d in Megatron-LM Megatron-Bridge verl; do
  echo "== $d =="
  if [ -d /mnt/data/projects/$d/.git ]; then echo GIT_OK; else echo NO_GIT; fi
  find /mnt/data/projects/$d -maxdepth 1 | wc -l
done
echo '--- setup log tail ---'
tail -12 /mnt/data/logs/setup.log
echo '--- envs ---'
ls /mnt/data/envs 2>/dev/null || echo '(empty)'
