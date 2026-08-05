#!/bin/bash
set -e
cd /mnt/data/wheels
/mnt/data/envs/megatron/bin/pip download --no-deps "nvidia-cuda-nvcc==13.3.73" -d /mnt/data/wheels -i https://pypi.tuna.tsinghua.edu.cn/simple 2>&1 | tail -1
ls -la /mnt/data/wheels/*nvcc*13.3.73*.whl
/mnt/data/miniconda3/bin/python - <<'PY'
import zipfile, glob
w = glob.glob('/mnt/data/wheels/nvidia_cuda_nvcc-13.3.73*.whl')[0]
z = zipfile.ZipFile(w)
for n in z.namelist():
    if 'nv/target' in n or n.endswith('bin/nvcc'):
        print(n)
PY
