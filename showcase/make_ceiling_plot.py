"""Accuracy-vs-chain-length ceiling plot for the paper/showcase."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "agent_math")

MODELS = [
    ("sft_hard", "SFT·训练4-5步", "#9aa5b1", "o"),
    ("sft_lc", "SFT·训练6-8步", "#f0b429", "s"),
    ("sft_mixed", "SFT·训练4-14步", "#4c78a8", "D"),
    ("sft_lm", "SFT·训练8-20步", "#1a7f37", "P"),
    ("sft_28", "SFT·训练16-28步", "#d62728", "X"),
]


def load_curve(tag):
    path = os.path.join(RES, f"eval_ceil_{tag}.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path, encoding="utf-8"))
    by_len = {}
    for p in d["per_sample"]:
        if p.get("kind") != "chain":
            continue
        L = p.get("length") or p.get("n_steps")
        by_len.setdefault(L, []).append(p)
    lens = sorted(by_len)
    acc = [sum(p["final_ok"] for p in by_len[L]) / len(by_len[L]) for L in lens]
    step = [sum((p.get("step_accuracy") or 0) for p in by_len[L]) / len(by_len[L]) for L in lens]
    return lens, acc, step


fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for tag, label, color, marker in MODELS:
    curve = load_curve(tag)
    if curve is None:
        continue
    lens, acc, step = curve
    axes[0].plot(lens, [a * 100 for a in acc], marker=marker, color=color, label=label, lw=2, ms=7)
    axes[1].plot(lens, [s * 100 for s in step], marker=marker, color=color, label=label, lw=2, ms=7)

for ax, title, ylab in [
    (axes[0], "最终答案正确率 vs 链长", "最终答案正确率 (%)"),
    (axes[1], "步骤正确率 vs 链长", "步骤正确率 (%)"),
]:
    ax.set_xlabel("链长（工具调用步数）", fontsize=11)
    ax.set_ylabel(ylab, fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xticks([6, 8, 10, 12, 16, 20, 24, 28])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")
    ax.set_ylim(-2, 105)

fig.suptitle("链长上限探索：训练分布决定稳定天花板（Qwen3-0.6B，greedy）", fontsize=13, y=1.0)
fig.tight_layout()
out = os.path.join(HERE, "..", "showcase_agentic", "fig_ceiling.png")
fig.savefig(out, dpi=160, bbox_inches="tight")
plt.close(fig)
print("saved", out)
