#!/bin/bash
python3 -c 'import json; d=json.load(open("/mnt/data/projects/chap11/results/megatron/meg2_canonical.json")); print("gpu:", d.get("gpu")); print("wall_s:", d.get("wall_time_s"))'
