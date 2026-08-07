"""Build leaner ceiling subsets to keep evals tractable."""
import json

SRC = "/mnt/data/projects/chap11/agent_math/data/test_ceiling.jsonl"
OUT = "/mnt/data/projects/chap11/agent_math/data"

rows = [json.loads(l) for l in open(SRC)]

# current models: chains 6-16 + sums 6-8 (12 samples each)
cur = []
for r in rows:
    if r["kind"] == "chain" and r["length"] in (6, 8, 10, 12, 16):
        cur.append(r)
    elif r["kind"] == "sum" and r["length"] in (6, 8):
        cur.append(r)
with open(f"{OUT}/test_ceil_current.jsonl", "w", encoding="utf-8") as f:
    for r in cur:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("current subset:", len(cur))

# sft_hard: chains 6-12 only
hard = [r for r in rows if r["kind"] == "chain" and r["length"] in (6, 8, 10, 12)]
with open(f"{OUT}/test_ceil_hard.jsonl", "w", encoding="utf-8") as f:
    for r in hard:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("hard subset:", len(hard))
