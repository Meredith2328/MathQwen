#!/bin/bash
set -u
echo "=== step23 wheels detached $(date) ==="
cd /mnt/data/wheels
cat > /mnt/data/scripts/dl_wheel_loop.sh <<'EOF'
#!/bin/bash
cd /mnt/data/wheels
while true; do
  curl -L -C - --retry 5 --retry-delay 10 --max-time 900 -o torch271cu128-cp310.whl \
    "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl"
  sz=$(stat -c%s torch271cu128-cp310.whl 2>/dev/null || echo 0)
  if [ "$sz" -gt 2800000000 ]; then echo "cp310 done $sz"; break; fi
  echo "$(date +%H:%M:%S) cp310 size=$sz"
  sleep 10
done
EOF
cat > /mnt/data/scripts/dl_wheel_loop312.sh <<'EOF'
#!/bin/bash
cd /mnt/data/wheels
while true; do
  curl -L -C - --retry 5 --retry-delay 10 --max-time 900 -o torch290cu128-cp312.whl \
    "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.9.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl"
  sz=$(stat -c%s torch290cu128-cp312.whl 2>/dev/null || echo 0)
  if [ "$sz" -gt 3000000000 ]; then echo "cp312 done $sz"; break; fi
  echo "$(date +%H:%M:%S) cp312 size=$sz"
  sleep 10
done
EOF
setsid nohup bash /mnt/data/scripts/dl_wheel_loop.sh > /tmp/wheel_cp310.log 2>&1 < /dev/null &
setsid nohup bash /mnt/data/scripts/dl_wheel_loop312.sh > /tmp/wheel_cp312.log 2>&1 < /dev/null &
echo "launched"
sleep 30
echo '--- sizes after 30s ---'
ls -la /mnt/data/wheels/*.whl | grep -E 'torch271cu128-cp310.whl|torch290cu128-cp312.whl'
tail -2 /tmp/wheel_cp310.log
