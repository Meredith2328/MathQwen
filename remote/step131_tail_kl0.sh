#!/bin/bash
tail -c 2500 /mnt/data/projects/chap11/verl/logs/verl_kl0.log | tr '\r' '\n' | grep -E 'Training Progress|step:[0-9]+ |val-core|kl_loss|rollout_corr/kl' | tail -5
ls -la /mnt/data/projects/chap11/verl/logs/verl_kl0.log
