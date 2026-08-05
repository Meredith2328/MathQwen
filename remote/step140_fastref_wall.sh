#!/bin/bash
python3 -c 'import json; d=json.load(open("/mnt/data/projects/chap11/results/verl/verl_fastref.json")); print("wall_s", d["wall_time_s"], "gpu", d["gpu"]["gpu0_util_avg"], "mem_peak", d["gpu"]["gpu0_mem_peak_mb"])'
