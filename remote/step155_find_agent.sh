#!/bin/bash
grep -rn -e 'class GSM8KAgent' /mnt/data/projects/Megatron-LM/ 2>/dev/null | head -3
