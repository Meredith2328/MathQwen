#!/bin/bash
set -e
cd /mnt/data/projects
tar -xzf megatron-lm.tar.gz
rm -f megatron-lm.tar.gz
echo "extract done:"
ls -d /mnt/data/projects/Megatron-LM
find /mnt/data/projects/Megatron-LM -maxdepth 1 | wc -l
echo '--- setup log tail ---'
tail -15 /mnt/data/logs/setup.log
echo '--- envs ---'
ls /mnt/data/envs 2>/dev/null || echo '(empty)'
