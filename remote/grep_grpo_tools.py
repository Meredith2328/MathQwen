path = "/mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py"
text = open(path, encoding="utf-8", errors="replace").read()
lines = text.splitlines()
for i, line in enumerate(lines, 1):
    low = line.lower()
    if any(k in low for k in [
        "tool", "execute", "parse", "result", "assistant", "loop", "max_iter", "turns",
    ]):
        print(f"{i}: {line.strip()[:170]}")
