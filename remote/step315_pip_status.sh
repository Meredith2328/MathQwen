#!/bin/bash
ps aux | grep 'pip install' | grep -v grep | head -3
echo "--- deps log head ---"
head -5 /mnt/data/logs_setup_deps.log 2>/dev/null
echo "--- pip version ---"
/mnt/data/envs/ds/bin/python -m pip --version 2>&1 | tail -1
