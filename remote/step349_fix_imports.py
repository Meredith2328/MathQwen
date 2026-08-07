"""Ensure re/json are imported in trl grpo_trainer module."""
P = "/mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py"
src = open(P).read()
if "import re" not in src.split("\n")[:80]:
    src = src.replace("import json", "import json\nimport re", 1) if "import json" in src else "import json\nimport re\n" + src
open(P, "w").write(src)
print("imports fixed")
