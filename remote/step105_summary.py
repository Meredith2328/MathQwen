import json, os, glob, re

def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None

def summarize(d):
    if not d:
        return None
    m = d.get("metrics", {}) or {}
    g = d.get("gpu", {}) or {}
    c = d.get("config", {}) or {}
    return {
        "exp": d.get("experiment"),
        "status": d.get("status"),
        "acc": m.get("eval_accuracy"),
        "n": m.get("eval_num_samples"),
        "wall_s": d.get("wall_time_s"),
        "gpu_avg": g.get("gpu0_util_avg"),
        "gpu_mem_avg_mb": g.get("gpu0_mem_avg_mb"),
        "gpu_mem_peak_mb": g.get("gpu0_mem_peak_mb"),
        "notes": (d.get("notes") or "")[:80],
    }

for track in ["deepspeed", "megatron", "verl"]:
    print(f"\n===== {track} =====")
    rows = []
    for p in sorted(glob.glob(f"/mnt/data/projects/chap11/results/{track}/*.json")):
        if p.endswith("_eval.json"):
            continue
        d = load(p)
        s = summarize(d)
        if s:
            rows.append(s)
    for s in rows:
        print(f"{s['exp']:24s} {s['status']:8s} acc={s['acc']} n={s['n']} wall={s['wall_s']}s "
              f"gpu_avg={s['gpu_avg']}% mem_avg={s['gpu_mem_avg_mb']}MB peak={s['gpu_mem_peak_mb']}MB  {s['notes']}")
