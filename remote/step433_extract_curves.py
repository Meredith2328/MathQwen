"""Extract reward/loss/kl curves from TRL training logs into JSON for the paper/showcase."""
import glob
import json
import os
import re

OUT = "/mnt/data/projects/chap11/results/agent_math/curves"
os.makedirs(OUT, exist_ok=True)

LOGS = {
    "grpo_v1_cold_sparse": "/mnt/data/projects/chap11/agent_math/wandb/run-20260806_035612-35jdr18x/files/output.log",
    "grpo_multistep_process": "/mnt/data/projects/chap11/logs/grpo_multistep.log",
    "grpo_hard_process": "/mnt/data/projects/chap11/logs/grpo_hard.log",
    "grpo_hard_outcome": "/mnt/data/projects/chap11/logs/grpo_hard_outcome.log",
    "grpo_hard_cold": "/mnt/data/projects/chap11/logs/grpo_hard_cold.log",
    "grpo_multitool": "/mnt/data/projects/chap11/logs/grpo_multitool.log",
}


def parse_log(path):
    rows = []
    text = open(path, encoding="utf-8", errors="replace").read()
    # each log dict is on one line like {'loss': ..., 'reward': ..., ...}
    for line in text.splitlines():
        m = re.search(r"\{'loss'.*\}", line)
        if not m:
            continue
        line = m.group(0)
        try:
            d = eval(line)
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        row = {}
        step = d.get("train/global_step") or d.get("step")
        row["step"] = len(rows) + 1 if step is None else step
        for k in ["reward", "reward_std", "kl", "entropy", "loss", "tools/call_frequency"]:
            if k in d:
                try:
                    row[k] = float(d[k])
                except Exception:
                    row[k] = d[k]
        rows.append(row)
    rows.sort(key=lambda r: r["step"])
    return rows


for name, path in LOGS.items():
    if not os.path.exists(path):
        print("missing", path)
        continue
    rows = parse_log(path)
    with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(name, len(rows), "rows; last reward:", rows[-1].get("reward") if rows else None)
