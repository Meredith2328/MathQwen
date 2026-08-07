import re

path = "/mnt/data/projects/chap11/logs/grpo_hard.log"
text = open(path, encoding="utf-8", errors="replace").read()
print("len:", len(text))
found = 0
for line in text.splitlines():
    if "loss" in line and found < 3:
        print(repr(line[:200]))
        found += 1
print("found:", found)
m = re.search(r"\{'loss'.*\}", text)
print("regex match:", bool(m))
first = m.group(0)
try:
    d = eval(first)
    print("eval ok, type:", type(d), "keys sample:", list(d.keys())[:5])
except Exception as e:
    print("eval failed:", e)
    print("line tail:", repr(first[-120:]))
