#!/bin/bash
/mnt/data/miniconda3/bin/python - <<'PY'
import json, glob
for p in sorted(glob.glob('/mnt/data/projects/chap11/results/deepspeed/ds_*.json')):
    d = json.load(open(p))
    m = d.get('metrics', {})
    cfg = d.get('config', {})
    print(p.split('/')[-1], '| acc:', m.get('eval_accuracy'), '| len:', m.get('eval_avg_response_length'),
          '| wall:', d.get('wall_time_s'), '| G:', cfg.get('num_generations'), '| beta:', cfg.get('beta'),
          '| lr:', cfg.get('lr'), '| reward:', cfg.get('reward'), '| r:', cfg.get('lora_r'))
PY
