#!/bin/bash
set -e
cd /mnt/data/projects
# clean broken bridge dir but keep 3rdparty/Megatron-LM populated copy
if [ -d Megatron-Bridge/3rdparty/Megatron-LM/megatron ] && [ ! -d /tmp/keep_mlm ]; then
  mv Megatron-Bridge/3rdparty/Megatron-LM /tmp/keep_mlm
fi
rm -rf Megatron-Bridge
tar -xzf megatron-bridge.tar.gz
rm -f megatron-bridge.tar.gz
if [ -d /tmp/keep_mlm ]; then
  mkdir -p Megatron-Bridge/3rdparty
  mv /tmp/keep_mlm Megatron-Bridge/3rdparty/Megatron-LM
fi
cp -r Megatron-Bridge /mnt/data/backup/Megatron-Bridge
echo "bridge restored:"
ls Megatron-Bridge/pyproject.toml
ls -d Megatron-Bridge/3rdparty/Megatron-LM/megatron
bash /mnt/data/scripts/step12_megatron_convert.sh
