#!/bin/bash
set -u
echo "=== step31 install serial $(date) ==="
pkill -9 -f 'pip install' 2>/dev/null || true
sleep 2
MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"
W310="/mnt/data/wheels/torch-2.7.1+cu128-cp310-cp310-manylinux_2_28_x86_64.whl"
W312="/mnt/data/wheels/torch-2.9.0+cu128-cp312-cp312-manylinux_2_28_x86_64.whl"

install_env() {
  local env=$1; local wheel=$2
  local marker=/mnt/data/logs/torch_${env}.done
  rm -f $marker
  cat > /mnt/data/scripts/torch_install_${env}.sh <<EOF
#!/bin/bash
/mnt/data/envs/${env}/bin/pip install $MIRROR "$wheel" > /mnt/data/logs/torch_${env}.log 2>&1
echo "\$?" > $marker
EOF
  setsid nohup bash /mnt/data/scripts/torch_install_${env}.sh > /dev/null 2>&1 < /dev/null &
  echo "launched $env"
}

install_env ha "$W310"
install_env ds "$W310"
install_env megatron "$W312"
install_env verl "$W312"

# wait for all markers (polling, so SSH timeout is harmless)
for i in $(seq 1 200); do
  done_count=$(ls /mnt/data/logs/torch_*.done 2>/dev/null | wc -l)
  if [ "$done_count" -ge 4 ]; then break; fi
  sleep 15
done
echo "--- installs finished ---"
for e in ha ds megatron verl; do
  if [ -f /mnt/data/logs/torch_${e}.done ]; then
    echo "$e: rc=$(cat /mnt/data/logs/torch_${e}.done)"
    /mnt/data/envs/$e/bin/python -c 'import torch; print("  torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_capability())' 2>&1 | tail -1
  else
    echo "$e: NOT DONE"
  fi
done
