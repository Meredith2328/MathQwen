import glob
import json
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "/mnt/data/projects/chap11/results"
for f in sorted(glob.glob(root + "/*/*.json")) + sorted(glob.glob(root + "/*.json")):
    try:
        d = json.load(open(f))
    except Exception as e:
        print(f.split("/")[-1], "ERROR", e)
        continue
    keys = {k: v for k, v in d.items() if k != "per_sample"}
    print(f.split("/")[-1], json.dumps(keys, ensure_ascii=False))
