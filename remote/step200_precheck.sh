#!/bin/bash
echo "=== GPU ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv
echo "=== disk ==="
df -h /mnt/data / | tail -3
echo "=== CPU/mem ==="
free -g | head -2
echo "=== envs ==="
ls /mnt/data/envs/ 2>/dev/null
echo "=== torch/cuda in ds env ==="
/mnt/data/envs/ds/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'sm', torch.cuda.get_device_capability())" 2>/dev/null
echo "=== bnb present? ==="
/mnt/data/envs/ds/bin/python -c "import bitsandbytes as bnb; print('bnb', bnb.__version__)" 2>&1 | tail -1
echo "=== peft present? ==="
/mnt/data/envs/ds/bin/python -c "import peft; print('peft', peft.__version__)" 2>&1 | tail -1
echo "=== trl present? ==="
/mnt/data/envs/ds/bin/python -c "import trl; print('trl', trl.__version__)" 2>&1 | tail -1
echo "=== model cache (70B?) ==="
ls /mnt/data/models/ 2>/dev/null | head
du -sh /mnt/data/hf_cache 2>/dev/null
