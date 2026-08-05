#!/usr/bin/env python3
"""Aggregate all experiment result JSONs into summary tables (markdown + latex)."""
import glob
import json
import os


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def main():
    base = "/mnt/data/projects/chap11/results"
    rows = []
    for track in ["original", "deepspeed", "megatron", "verl"]:
        for p in sorted(glob.glob(f"{base}/{track}/*.json")):
            if track == "original":
                if not p.endswith("_eval.json"):
                    continue
                d = load(p)
                if not d:
                    continue
                rows.append({
                    "track": track,
                    "exp": os.path.basename(p).replace("_eval.json", ""),
                    "status": "success",
                    "acc": d.get("accuracy"),
                    "len": d.get("avg_response_length"),
                    "wall_s": None,
                    "gpu": {},
                    "config": {},
                    "train": {},
                })
                continue
            if p.endswith("_eval.json"):
                continue
            d = load(p)
            if not d:
                continue
            m = d.get("metrics", {}) or {}
            rows.append({
                "track": track,
                "exp": d.get("experiment", os.path.basename(p)),
                "status": d.get("status"),
                "acc": m.get("eval_accuracy"),
                "len": m.get("eval_avg_response_length"),
                "wall_s": d.get("wall_time_s"),
                "gpu": d.get("gpu", {}),
                "config": d.get("config", {}),
                "train": d.get("train", {}),
            })

    print("=== SUMMARY ===")
    print(f"{'track':<10} {'exp':<24} {'status':<8} {'acc':>6} {'len':>7} {'wall_s':>8}")
    for r in rows:
        acc = f"{r['acc']:.3f}" if r["acc"] is not None else "-"
        ln = f"{r['len']:.1f}" if r["len"] is not None else "-"
        ws = r["wall_s"] if r["wall_s"] is not None else "-"
        st = str(r["status"] or "-")
        print(f"{r['track']:<10} {r['exp']:<24} {st:<8} {acc:>6} {ln:>7} {ws:>8}")

    with open("/mnt/data/projects/chap11/results/summary.json", "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("\nwrote summary.json")


if __name__ == "__main__":
    main()
