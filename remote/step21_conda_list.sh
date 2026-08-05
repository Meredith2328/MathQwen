#!/bin/bash
/mnt/data/miniconda3/bin/python - <<'PY'
import json
d = json.load(open('/tmp/pytorch_repodata.json'))
pkgs = d['packages']
import collections
cnt = collections.Counter()
versions = collections.defaultdict(list)
for k, v in pkgs.items():
    if k.startswith('pytorch-'):
        ver = v['version']
        cnt[ver] += 1
        if ver in ('2.7.1', '2.9.0', '2.8.0'):
            versions[ver].append((v['build'], v.get('size', 0)))
print('version counts:')
for ver, n in sorted(cnt.items(), key=lambda x: x[0]):
    print(' ', ver, n)
print()
for ver in ('2.7.1', '2.8.0', '2.9.0'):
    print(f'--- {ver} builds ---')
    for b, s in versions.get(ver, [])[:10]:
        print('  ', b, s)
PY
