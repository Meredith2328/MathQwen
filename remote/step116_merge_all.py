"""Merge *_eval.json into the corresponding experiment result JSON (all tracks)."""
import json, glob, os, re

for track in ["original", "deepspeed", "megatron", "verl"]:
    d = f"/mnt/data/projects/chap11/results/{track}"
    if not os.path.isdir(d):
        continue
    for ep in glob.glob(os.path.join(d, "*_eval.json")):
        base = ep[: -len("_eval.json")] + ".json"
        if not os.path.exists(base):
            print("skip (no base):", base)
            continue
        r = json.load(open(base))
        e = json.load(open(ep))
        r["metrics"] = {
            "eval_accuracy": e.get("accuracy"),
            "eval_avg_reward": e.get("avg_reward"),
            "eval_avg_response_length": e.get("avg_response_length"),
            "eval_num_samples": e.get("num_samples"),
        }
        r["eval_json"] = json.dumps(e, ensure_ascii=False)
        json.dump(r, open(base, "w"), ensure_ascii=False, indent=2)
        print("merged", os.path.basename(ep), "->", os.path.basename(base),
              "acc=", e.get("accuracy"))
