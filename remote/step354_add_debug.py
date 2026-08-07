"""Insert debug print into the tool-call conversion patch (env-gated)."""
P = "/mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py"
src = open(P).read()
old = """                _converted.append([_msg])
            completions = _converted"""
new = """                _converted.append([_msg])
            if os.environ.get("TRL_TOOL_DEBUG"):
                print("TRL_TOOL_DEBUG first completion:", repr(completions[0][:300]), flush=True)
            completions = _converted"""
assert old in src, "pattern not found"
src = src.replace(old, new)
if "import os" not in src.split("\n")[:40]:
    src = src.replace("import json\nimport re", "import json\nimport os\nimport re", 1)
open(P, "w").write(src)
print("debug added")
