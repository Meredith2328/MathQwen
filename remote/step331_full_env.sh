#!/bin/bash
set -eu
echo "=== scp full env ==="
setsid bash -c 'nohup sshpass -p "${REMOTE_PASSWORD}" scp -o StrictHostKeyChecking=no ubuntu@36.103.177.241:/tmp/ds_full.tar.gz /mnt/data/ds_full.tar.gz > /mnt/data/scp_full.log 2>&1 < /dev/null & echo $! > /tmp/scp2_pid'
sleep 5
echo "scp pid: $(cat /tmp/scp2_pid 2>/dev/null)"
# wait for scp to finish
while ps -p $(cat /tmp/scp2_pid 2>/dev/null) > /dev/null 2>&1; do sleep 10; done
ls -la /mnt/data/ds_full.tar.gz
echo "=== replace env ==="
case "/mnt/data/envs/ds" in
  /mnt/data/envs/*) ;;
  *) echo "refusing"; exit 1 ;;
esac
rm -rf /mnt/data/envs/ds
mkdir -p /mnt/data/envs
tar xzf /mnt/data/ds_full.tar.gz -C /mnt/data/envs
echo EXTRACTED
/mnt/data/envs/ds/bin/python - <<'PY'
import torch, transformers, trl, peft, accelerate, datasets, wandb
print("torch", torch.__version__, "sm", torch.cuda.get_device_capability(), "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__, "trl", trl.__version__, "peft", peft.__version__)
PY
echo "=== ENV_FULL_OK ==="
