#!/bin/bash
ls -la /mnt/data/projects/
echo '--- find megatron dirs ---'
find /mnt/data/projects -maxdepth 2 -name 'megatron' -o -maxdepth 2 -name 'train_rl.py' 2>/dev/null | head
