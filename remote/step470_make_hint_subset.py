"""Build a chain-only subset of the ceiling test for the length-hint probe."""
import json

SRC = "/mnt/data/projects/chap11/agent_math/data/test_ceiling.jsonl"
OUT = "/mnt/data/projects/chap11/agent_math/data/test_hint_probe.jsonl"

rows = [json.loads(l) for l in open(SRC)]
keep = [r for r in rows if r["kind"] == "chain" and r["length"] in (8, 12, 24, 26, 28)]
with open(OUT, "w", encoding="utf-8") as f:
    for r in keep:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("hint probe samples:", len(keep))
