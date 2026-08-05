#!/bin/bash
cp -f /mnt/data/projects/chap11/results/verl_backup/verl_n4.json /mnt/data/projects/chap11/results/verl/verl_n4.json
cp -f /mnt/data/projects/chap11/results/verl_backup/verl_n4_eval.json /mnt/data/projects/chap11/results/verl/verl_n4_eval.json
python3 /mnt/data/scripts/step116_merge_all.py 2>/dev/null | grep verl_n4
python3 -c 'import json; d=json.load(open("/mnt/data/projects/chap11/results/verl/verl_n4.json")); print(d["status"], d["metrics"])'
