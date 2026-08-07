path = "/mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py"
text = open(path, encoding="utf-8", errors="replace").read()
lines = text.splitlines()
for i in range(2119, min(2260, len(lines))):
    print(f"{i+1}: {lines[i]}")
