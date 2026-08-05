#!/bin/bash
# Collect full environment info for reproducibility (run on the dual-5090 box).
set -u
OUT=/tmp/env_dump
mkdir -p $OUT

echo "=== system ==="
echo "hostname: $(hostname)" > $OUT/system.txt
uname -a >> $OUT/system.txt
cat /etc/os-release | head -2 >> $OUT/system.txt
ldd --version | head -1 >> $OUT/system.txt
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv >> $OUT/system.txt
echo "cpu: $(nproc) cores" >> $OUT/system.txt
free -g | head -2 >> $OUT/system.txt
df -h / /mnt/data 2>/dev/null >> $OUT/system.txt
echo "python default: $(python3 --version 2>&1)" >> $OUT/system.txt

echo "=== pip freeze per env ==="
for env in ha ds megatron verl; do
  P=/mnt/data/envs/$env/bin/python
  if [ -x "$P" ]; then
    echo "--- $env ---" > $OUT/env_$env.txt
    $P --version >> $OUT/env_$env.txt 2>&1
    $P -m pip freeze >> $OUT/env_$env.txt 2>/dev/null
  fi
done

echo "=== torch/cuda details ==="
for env in ha ds megatron verl; do
  P=/mnt/data/envs/$env/bin/python
  if [ -x "$P" ]; then
    echo "--- $env ---" >> $OUT/torch_info.txt
    $P -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| sm', torch.cuda.get_device_capability()); print('xformers:', __import__('xformers', fromlist=['x']).__version__ if __import__('importlib').util.find_spec('xformers') else 'none')" >> $OUT/torch_info.txt 2>&1
  fi
done

echo "=== key paths ===" >> $OUT/paths.txt
echo "models:" >> $OUT/paths.txt
ls -la /mnt/data/models/ >> $OUT/paths.txt 2>/dev/null
echo "datasets:" >> $OUT/paths.txt
ls /mnt/data/datasets/ >> $OUT/paths.txt 2>/dev/null
echo "hf cache sizes:" >> $OUT/paths.txt
du -sh /home/ubuntu/hf_cache /mnt/data/hf_cache 2>/dev/null >> $OUT/paths.txt
echo "envs:" >> $OUT/paths.txt
ls /mnt/data/envs/ >> $OUT/paths.txt
echo "scripts count:" >> $OUT/paths.txt
ls /mnt/data/scripts/*.sh /mnt/data/scripts/*.py 2>/dev/null | wc -l >> $OUT/paths.txt

tar czf /tmp/env_dump.tar.gz -C /tmp env_dump
ls -la /tmp/env_dump.tar.gz
