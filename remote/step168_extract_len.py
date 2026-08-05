"""Extract per-step training metrics from the Verl canonical log (for showcase figures)."""
import json
import re

LOG = "/mnt/data/projects/chap11/verl/logs/canonical.log"
out = []
step_re = re.compile(r"training/global_step:(\d+)")
len_re = re.compile(r"response_length/mean:([0-9.]+)")
acc_re = re.compile(r"val-core/openai/gsm8k/acc/mean@1:np.float64\(([0-9.]+)\)")
rew_re = re.compile(r"critic/rewards/mean:([0-9.]+)")

cur = {}
for line in open(LOG, encoding="utf-8", errors="ignore"):
    m = step_re.search(line)
    if m:
        cur["step"] = int(m.group(1))
    ml = len_re.search(line)
    if ml and "step" in cur:
        cur["len"] = float(ml.group(1))
    ma = acc_re.search(line)
    if ma:
        cur["val_acc"] = float(ma.group(1))
    mr = rew_re.search(line)
    if mr:
        cur["reward"] = float(mr.group(1))
    if cur.get("step") is not None and len(cur) >= 2 and (cur.get("val_acc") is not None or True):
        snapshot = dict(cur)
        if snapshot not in out:
            out.append(snapshot)

with open("/mnt/data/projects/chap11/showcase/verl_train_curve.json", "w") as f:
    json.dump(out, f, indent=1)
print("rows:", len(out))
for r in out[-8:]:
    print(r)
