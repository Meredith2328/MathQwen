#!/bin/bash
set -u
echo "=== step25 wheels restart $(date) ==="
pkill -f 'dl_wheel_loop' 2>/dev/null || true
pkill -f 'curl -L -C' 2>/dev/null || true
sleep 2

cat > /mnt/data/scripts/dl310.sh <<'EOF'
#!/bin/bash
cd /mnt/data/wheels
while true; do
  curl -L -C - --retry 3 --retry-delay 5 --max-time 240 -o torch271cu128-cp310.whl \
    "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl"
  sz=$(stat -c%s torch271cu128-cp310.whl 2>/dev/null || echo 0)
  if [ "$sz" -gt 2800000000 ]; then echo "cp310 DONE $sz"; break; fi
  sleep 5
done
EOF
cat > /mnt/data/scripts/dl312.sh <<'EOF'
#!/bin/bash
cd /mnt/data/wheels
while true; do
  curl -L -C - --retry 3 --retry-delay 5 --max-time 240 -o torch290cu128-cp312.whl \
    "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.9.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl"
  sz=$(stat -c%s torch290cu128-cp312.whl 2>/dev/null || echo 0)
  if [ "$sz" -gt 3000000000 ]; then echo "cp312 DONE $sz"; break; fi
  sleep 5
done
EOF

setsid nohup bash /mnt/data/scripts/dl310.sh > /tmp/w310.log 2>&1 < /dev/null &
setsid nohup bash /mnt/data/scripts/dl312.sh > /tmp/w312.log 2>&1 < /dev/null &
echo "launched"
sleep 45
ls -la /mnt/data/wheels/*.whl | grep -E 'torch271cu128-cp310.whl|torch290cu128-cp312.whl'
