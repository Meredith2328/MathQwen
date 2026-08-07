path = "/mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py"
text = open(path, encoding="utf-8", errors="replace").read()
lines = text.splitlines()
for i, line in enumerate(lines, 1):
    if "peft_config" in line or "is_peft" in line or "PeftModel" in line:
        print(f"{i}: {line.strip()[:170]}")
