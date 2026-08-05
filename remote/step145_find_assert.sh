#!/bin/bash
grep -rn -e 'exit_interval should be divisible' /mnt/data/projects/Megatron-LM/ 2>/dev/null | head -3
