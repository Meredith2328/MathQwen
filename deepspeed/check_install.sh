#!/bin/bash
echo "=== ds pip procs ==="
ps -o pid,etime,pcpu,cmd | grep -E 'envs/ds/bin.*pip' | grep -v grep
echo "=== biggest cached wheels ==="
find ~/.cache/pip/http -type f -size +10M -exec ls -lh {} \; 2>/dev/null | sort -k5 -h | tail -10
echo "=== site-packages ==="
ls /mnt/data/envs/ds/lib/python3.10/site-packages 2>/dev/null | wc -l
du -sh /mnt/data/envs/ds
echo "=== speed now (10s each) ==="
for f in "nvidia_cudnn_cu12-9.7.1.26-py3-none-manylinux_2_27_x86_64.whl" "torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl"; do
  echo "-- $f"
  curl -s -m 10 -o /dev/null -w '  rate %{speed_download}B/s bytes %{size_download}\n' "https://mirrors.aliyun.com/pytorch-wheels/cu128/$f"
done
echo "=== ds torch? ==="
/mnt/data/envs/ds/bin/python -c "import torch; print(torch.__version__)" 2>&1 | tail -1
