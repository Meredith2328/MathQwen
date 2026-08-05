#!/usr/bin/env python
"""Merge train/eval/gpu JSONs into the unified per-experiment result JSON."""

import json
import os


RES = "/mnt/data/projects/chap11/results/deepspeed"
EXP = os.environ.get("EXP", "")


def load(name):
    p = os.path.join(RES, name)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def main():
    train = load(f"{EXP}_train.json")
    evald = load(f"{EXP}_eval.json")
    stats = load(f"{EXP}_gpu_stats.json")
    g = train.get("metrics", {})

    acc = evald.get("accuracy")
    rew = evald.get("avg_reward")
    avg_len = evald.get("avg_response_length")
    gu = [v for k, v in stats.items() if k.endswith("_util_avg")]
    gm = [v for k, v in stats.items() if k.endswith("_mem_avg_mb")]
    gpu_util = round(sum(gu) / len(gu), 1) if gu else None
    gpu_mem = round(sum(gm) / len(gm)) if gm else None

    wall = g.get("wall_time_s")
    cfg = train.get("config", {})
    prompts = cfg.get("prompts_per_step_total", 64)
    steps = g.get("train_final_step")
    thr = None
    if wall and steps and prompts:
        gen_tokens = prompts * cfg.get("num_generations", 8) * cfg.get("max_completion_length", 512)
        thr = round(gen_tokens * steps / wall, 1)

    merged = {
        "track": "deepspeed",
        "experiment": EXP,
        "status": "success" if train.get("status") == "success" else "failed",
        "config": cfg,
        "metrics": {
            "eval_accuracy": acc,
            "eval_avg_reward": rew,
            "eval_avg_response_length": avg_len,
            "train_final_reward": g.get("train_final_reward"),
            "train_final_kl": g.get("train_final_kl"),
            "wall_time_s": wall,
            "gpu_util_avg": gpu_util,
            "gpu_mem_avg_mb": gpu_mem,
            "throughput_tokens_s": thr,
        },
        "log": f"/mnt/data/projects/chap11/deepspeed/logs/{EXP}.log",
        "model_dir": train.get("model_dir"),
    }
    out = os.path.join(RES, f"{EXP}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    print("WROTE", out)


if __name__ == "__main__":
    main()
