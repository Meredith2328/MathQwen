path = "/mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_config.py"
text = open(path, encoding="utf-8", errors="replace").read()
lines = text.splitlines()
for i, line in enumerate(lines, 1):
    low = line.strip()
    if any(k in low for k in ["top_p", "temperature", "num_generations", "max_tool"]):
        print(f"{i}: {low[:160]}")
