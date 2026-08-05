#!/bin/bash
tail -c 2200 /mnt/data/projects/chap11/verl/logs/verl_gmem03.log | tr '\r' '\n' | grep -E 'Training Progress|step:[0-9]+ |timing_s/step' | tail -3
