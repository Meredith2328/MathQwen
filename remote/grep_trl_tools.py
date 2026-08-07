import os
import re

root = "/mnt/data/envs/ds/lib/python3.10/site-packages/trl"
patterns = ["tool_call", "tool_response", "tool_call_id", "max_turns", "turns"]
for dirpath, _, files in os.walk(root):
    for fn in files:
        if not fn.endswith(".py"):
            continue
        path = os.path.join(dirpath, fn)
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        for pat in patterns:
            if pat in text:
                for i, line in enumerate(text.splitlines(), 1):
                    if pat in line:
                        print(f"{path}:{i}: {line.strip()[:150]}")
