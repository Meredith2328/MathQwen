#!/bin/bash
/mnt/data/miniconda3/bin/python - <<'PY'
import requests, json
try:
    r = requests.get("https://pypi.org/pypi/nvidia-resiliency-ext/0.6.0/json", timeout=60)
    print("HTTP", r.status_code)
    d = r.json()
    for f in d["urls"]:
        print(f["filename"], f["url"])
except Exception as e:
    print("ERR", e)
PY
