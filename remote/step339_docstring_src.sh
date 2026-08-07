#!/bin/bash
ls /mnt/data/envs/ds/lib/python3.10/site-packages/transformers/utils/ | grep -i docstring
grep -n 'Args' /mnt/data/envs/ds/lib/python3.10/site-packages/transformers/utils/docstring.py 2>/dev/null | head -8
