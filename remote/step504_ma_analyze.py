"""Analyze MultiApp-Agent results: base vs SFT vs GRPO, per-split and
per-template, plus leak-audit plots (web held-out app), and push a summary to
W&B."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    return json.load(open(path))


def tag_stats(instances):
    by = {}
    for r in instances:
        by.setdefault(r["tag"], []).append(r)
    out = {}
    for tag, rows in by.items():
        out[tag] = {
            "n": len(rows),
            "pass": round(sum(x["verified"] for x in rows) / len(rows), 4),
            "step_acc": round(sum(x["step_acc"] for x in rows) / len(rows), 4),
            "args_acc": round(sum(x["args_acc"] for x in rows) / len(rows), 4),
            "exact_plan": round(sum(x["exact_plan"] for x in rows) / len(rows), 4),
            "avg_calls": round(sum(x["calls"] for x in rows) / len(rows), 2),
            "plan_len": rows[0]["plan_len"],
        }
    return out


def split_metrics(instances):
    web = [r for r in instances if r["tag"] in ("web_research", "web_db")]
    novel = [r for r in instances if r["tag"] in ("multi_app_plan", "terminal_fix", "calendar_multi", "text_join_flow")]
    trained = [r for r in instances if r not in web and r not in novel]

    def agg(rows, name):
        if not rows:
            return {f"{name}_pass": None, f"{name}_step_acc": None}
        return {
            f"{name}_pass": round(sum(x["verified"] for x in rows) / len(rows), 4),
            f"{name}_step_acc": round(sum(x["step_acc"] for x in rows) / len(rows), 4),
            f"{name}_args_acc": round(sum(x["args_acc"] for x in rows) / len(rows), 4),
            f"{name}_exact_plan": round(sum(x["exact_plan"] for x in rows) / len(rows), 4),
            f"{name}_n": len(rows),
        }

    m = {
        "all_pass": round(sum(x["verified"] for x in instances) / len(instances), 4),
        "all_step_acc": round(sum(x["step_acc"] for x in instances) / len(instances), 4),
        "all_args_acc": round(sum(x["args_acc"] for x in instances) / len(instances), 4),
        "all_exact_plan": round(sum(x["exact_plan"] for x in instances) / len(instances), 4),
        "all_avg_calls": round(sum(x["calls"] for x in instances) / len(instances), 2),
        "all_exec_errors": int(sum(x["exec_errors"] for x in instances)),
    }
    m.update(agg(web, "web_heldout"))
    m.update(agg(novel, "novel_combo"))
    m.update(agg(trained, "trained_apps"))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="/mnt/data/projects/chap11/ma_bench/results")
    ap.add_argument("--out-dir", default="/mnt/data/projects/chap11/ma_bench/analysis")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--exp", default="ma_benchmark")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    runs = {}
    for name in ("base", "sft", "grpo"):
        p = os.path.join(args.results_dir, f"{name}_test.json")
        if os.path.exists(p):
            runs[name] = load(p)
    if not runs:
        print("no merged results found; run step526 first")
        return 1

    table = {}
    per_tag = {}
    for name, d in runs.items():
        table[name] = split_metrics(d["instances"])
        per_tag[name] = tag_stats(d["instances"])

    # ---- markdown report ----
    lines = ["# MultiApp-Agent Results\n"]
    lines.append("| model | pass | step_acc | args_acc | exact_plan | web_heldout | novel_combo | trained_apps | avg_calls | exec_errors |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, m in table.items():
        def f(v):
            return "n/a" if v is None else f"{v*100:.1f}"
        lines.append(
            f"| {name} | {f(m['all_pass'])} | {f(m['all_step_acc'])} | {f(m['all_args_acc'])} | "
            f"{f(m['all_exact_plan'])} | {f(m['web_heldout_pass'])} | {f(m['novel_combo_pass'])} | "
            f"{f(m['trained_apps_pass'])} | {m['all_avg_calls']} | {m['all_exec_errors']} |")
    lines.append("")
    lines.append("## Per-template pass rate\n")
    tags = sorted(per_tag[next(iter(per_tag))])
    lines.append("| tag | steps | " + " | ".join(per_tag.keys()) + " |")
    lines.append("|---|" + "---|" * (len(per_tag) + 1))
    for tag in tags:
        cells = [str(per_tag[next(iter(per_tag))][tag]["plan_len"])]
        for name in per_tag:
            v = per_tag[name][tag]["pass"]
            cells.append(f"{v*100:.1f}")
        lines.append("| " + tag + " | " + " | ".join(cells) + " |")
    report = "\n".join(lines)
    with open(os.path.join(args.out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(report)

    # ---- plots ----
    names = list(runs)
    colors = {"base": "#b0bec5", "sft": "#42a5f5", "grpo": "#ef5350"}
    metrics = ["all_pass", "all_step_acc", "all_args_acc", "all_exact_plan",
               "web_heldout_pass", "novel_combo_pass", "trained_apps_pass"]
    labels = ["Pass", "Step acc", "Args acc", "Exact plan",
              "Web (held-out)", "Novel combos", "Trained apps"]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(metrics))
    w = 0.8 / len(names)
    for j, name in enumerate(names):
        vals = [table[name].get(m) for m in metrics]
        vals = [0.0 if v is None else v for v in vals]
        ax.bar(x + (j - (len(names) - 1) / 2) * w, vals, w, label=name, color=colors.get(name, None))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12)
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.set_title("MultiApp-Agent: Qwen3-0.6B base vs SFT vs GRPO")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "overview.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 6))
    tags_sorted = sorted(per_tag[next(iter(per_tag))], key=lambda t: -per_tag[next(iter(per_tag))][t]["plan_len"])
    x = np.arange(len(tags_sorted))
    for j, name in enumerate(names):
        vals = [per_tag[name][t]["pass"] for t in tags_sorted]
        ax.bar(x + (j - (len(names) - 1) / 2) * w, vals, w, label=name, color=colors.get(name, None))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n({per_tag[next(iter(per_tag))][t]['plan_len']}st)" for t in tags_sorted],
                       rotation=35, ha="right")
    ax.set_ylabel("pass rate")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.set_title("Pass rate by template (number of expert steps in parentheses)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "by_tag.png"), dpi=150)
    plt.close(fig)

    # instance-level scatter: plan_len vs verified
    fig, ax = plt.subplots(figsize=(9, 5))
    for j, name in enumerate(names):
        insts = runs[name]["instances"]
        lens = [r["plan_len"] for r in insts]
        ok = [1 if r["verified"] else 0 for r in insts]
        jitter = (np.random.default_rng(j).random(len(insts)) - 0.5) * 0.25
        ax.scatter(lens, [v + j for v, j in zip(ok, jitter)], s=22, alpha=0.55, label=name,
                   color=colors.get(name, None))
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["fail", "pass"])
    ax.set_xlabel("expert steps")
    ax.legend()
    ax.set_title("Instance-level outcome vs trajectory length")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "scatter.png"), dpi=150)
    plt.close(fig)

    summary = {"table": table, "per_tag": per_tag}
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    print(report)
    print("wrote", args.out_dir)

    if args.wandb:
        import wandb
        run = wandb.init(project="agenticrl", entity="10pi-fudan-university-school-of-management",
                         name=args.exp, job_type="eval", reinit=True)
        for name, m in table.items():
            wandb.log({f"ma/{name}/{k}": v for k, v in m.items() if v is not None})
        for name, tags in per_tag.items():
            for tag, m in tags.items():
                wandb.log({f"ma/{name}/tag/{tag}/pass": m["pass"]})
        wandb.log({"ma/report": wandb.Html(report)})
        for p in ("overview.png", "by_tag.png", "scatter.png"):
            wandb.log({f"ma/{p}": wandb.Image(os.path.join(args.out_dir, p))})
        wandb.finish()
    print("MA_ANALYZE_OK")
    return 0


if __name__ == "__main__":
    main()
