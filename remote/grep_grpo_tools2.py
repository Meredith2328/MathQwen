path = "/mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py"
text = open(path, encoding="utf-8", errors="replace").read()
lines = text.splitlines()
start = max(0, 1000)
for i, line in enumerate(lines[start:], start + 1):
    low = line.lower()
    if any(k in low for k in ["tool", "parse_response", "completion_ids", "generate"]):
        print(f"{i}: {line.strip()[:180]}")
