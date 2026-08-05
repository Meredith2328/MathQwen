#!/bin/bash
set -e
cd /mnt/data/projects
tar -xzf megatron-lm.tar.gz
rm -f megatron-lm.tar.gz
mv megatron-lm Megatron-LM
mkdir -p /mnt/data/backup
cp -r Megatron-LM /mnt/data/backup/Megatron-LM
echo "restored + backed up:"
ls -d /mnt/data/projects/Megatron-LM /mnt/data/backup/Megatron-LM
bash /mnt/data/scripts/step12_megatron_convert.sh
