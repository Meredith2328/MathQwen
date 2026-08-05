#!/bin/bash
tail -c 2500 /mnt/data/projects/chap11/verl/logs/verl_n16.log | tr '\r' '\n' | grep -E 'Training Progress|step:[0-9]+ |val-core' | tail -4
ls -la /mnt/data/projects/chap11/verl/logs/verl_n16.log
