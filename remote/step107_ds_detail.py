import json, glob, os

def load(p):
    try:
        return json.load(open(p))
    except Exception as e:
        return {"err": str(e)}

print(f"{'exp':18s} {'acc':>5s} {'n':>4s} {'train_s':>8s} {'wall_s':>8s} {'gpu_avg':>7s} {'gpu_peakMB':>10s} {'mem_avgMB':>9s} {'lr':>8s} {'G':>3s} {'beta':>6s} {'reward':>14s} {'lora':>5s} {'dist':>8s}")
for p in sorted(glob.glob("/mnt/data/projects/chap11/results/deepspeed/*.json")):
    if p.endswith("_eval.json") or p.endswith("smoke"):
        continue
    d = load(p)
    if d.get("err"):
        print(p, d)
        continue
    c = d.get("config", {}) or {}
    m = d.get("metrics", {}) or {}
    g = d.get("gpu", {}) or {}
    tr = d.get("train", {}) or {}
    dist = ""
    if "ddp" in p: dist = "DDP"
    elif "zero3" in p: dist = "ZeRO3"
    elif "1gpu" in p: dist = "1GPU"
    else: dist = "ZeRO2"
    print(f"{d.get('experiment',''):18s} {str(m.get('eval_accuracy')):>5s} {str(m.get('eval_num_samples')):>4s} "
          f"{str(round(tr.get('wall_time_s',0))) if tr.get('wall_time_s') else '-':>8s} {str(d.get('wall_time_s')):>8s} "
          f"{str(g.get('gpu0_util_avg')):>7s} {str(g.get('gpu0_mem_peak_mb')):>10s} {str(g.get('gpu0_mem_avg_mb')):>9s} "
          f"{str(c.get('lr')):>8s} {str(c.get('num_generations')):>3s} {str(c.get('beta')):>6s} {str(c.get('reward')):>14s} "
          f"{str(c.get('lora_r')):>5s} {dist:>8s}")
