#!/bin/bash
set -e
echo "=== fix CRLF in bridge scripts $(date) ==="
find /mnt/data/projects/Megatron-Bridge/scripts -name '*.sh' -exec sed -i 's/\r$//' {} \;
find /mnt/data/projects/Megatron-Bridge -maxdepth 1 -name '*.sh' -exec sed -i 's/\r$//' {} \; 2>/dev/null || true
head -3 /mnt/data/projects/Megatron-Bridge/scripts/conversion/convert.sh
bash /mnt/data/scripts/step58_convert.sh
