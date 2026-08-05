#!/bin/bash
curl -s --max-time 180 https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch/linux-64/repodata.json -o /tmp/pytorch_repodata.json
/mnt/data/miniconda3/bin/python - <<'PY'
import json
d = json.load(open('/tmp/pytorch_repodata.json'))
pkgs = d['packages']
print('total packages:', len(pkgs))
def show(ver, cuda):
    hits = []
    for k, v in pkgs.items():
        if k.startswith(f'pytorch-{ver}') and cuda in v.get('build', ''):
            hits.append((v['version'], v['build'], v.get('size', 0)))
    print(f'--- pytorch {ver} {cuda}: {len(hits)} builds')
    for h in hits[:8]:
        print(h)
show('2.7.1', 'cuda12.8')
show('2.9.0', 'cuda12.8')
show('2.9.0', 'cuda12.9')
PY
