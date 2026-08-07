#!/bin/bash
ls -la /mnt/data/envs/ds/bin/python* 2>/dev/null | head -5
/mnt/data/envs/ds/bin/python -c 'import sys; print(sys.version)' 2>&1 | tail -1
