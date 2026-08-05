"""Generate showcase figures for the best checkpoint (Verl canonical 68.8%)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------- 1) framework comparison bar chart ----------
accs = [
    ("基线\nQwen3-0.6B", 42.2),
    ("HelloAgents\nSFT", 57.0),
    ("HelloAgents\nGRPO(默认)", 2.4),
    ("DeepSpeed\nGRPO", 46.8),
    ("Megatron-LM\nGRPO", 52.6),
    ("Verl\nGRPO", 68.8),
]
names = [a[0] for a in accs]
vals = [a[1] for a in accs]
colors = ["#9aa5b1", "#f0b429", "#d64545", "#4c78a8", "#72b7b2", "#54a24b"]

fig, ax = plt.subplots(figsize=(10, 5.2))
bars = ax.bar(names, vals, color=colors, edgecolor="black", linewidth=0.5)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")
ax.axhline(42.2, color="#333", ls="--", lw=1, alpha=0.7)
ax.text(5.35, 43.0, "基线 42.2%", fontsize=9, color="#333")
ax.set_ylim(0, 78)
ax.set_ylabel("GSM8K test 准确率 (%)", fontsize=12)
ax.set_title("四框架 GSM8K GRPO 对比（Qwen3-0.6B，500 题 greedy）", fontsize=13, pad=12)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_framework_compare.png"), dpi=160)
plt.close(fig)

# ---------- 2) Verl canonical training curve ----------
steps = [0, 12, 24, 36, 45]
val_acc = [0.186, 0.384, 0.604, 0.672, 0.686]

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(steps, val_acc, "o-", color="#54a24b", lw=2.2, ms=8, label="验证集准确率 (500 题)")
for s, a in zip(steps, val_acc):
    ax.annotate(f"{a:.3f}", (s, a), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=10)
ax.axhline(0.688, color="#c0392b", ls="--", lw=1.2)
ax.text(1.5, 0.70, "测试集 68.8% (500 题)", fontsize=10, color="#c0392b")
ax.set_xlabel("训练步 (global step)", fontsize=12)
ax.set_ylabel("准确率", fontsize=12)
ax.set_title("Verl GRPO 训练曲线（FSDP 全参 + vLLM，45 步 / 27 min）", fontsize=13, pad=12)
ax.set_xlim(-1, 47)
ax.set_ylim(0.1, 0.78)
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_verl_curve.png"), dpi=160)
plt.close(fig)

# ---------- 3) case study: base vs best checkpoint ----------
base = load(os.path.join(RESULTS, "original", "baseline_eval.json"))
best = load(os.path.join(RESULTS, "verl", "canonical_eval.json"))
bmap = {s["question"]: s for s in base["per_sample"]}
rows = []
for s in best["per_sample"]:
    b = bmap.get(s["question"])
    if b is None:
        continue
    rows.append({
        "q": s["question"],
        "truth": s["truth"],
        "base_pred": b["pred"],
        "base_ok": b["correct"],
        "best_pred": s["pred"],
        "best_ok": s["correct"],
    })

learned = [r for r in rows if (not r["base_ok"]) and r["best_ok"]]
regressed = [r for r in rows if r["base_ok"] and (not r["best_ok"])]
print(f"base wrong -> best correct: {len(learned)}; base correct -> best wrong: {len(regressed)}")

picks = learned[:3] + (learned[10:11] if len(learned) > 10 else [])


def wrap(text, n=38):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return "\n".join(lines)


fig, axes = plt.subplots(len(picks), 1, figsize=(11, 4.4 * len(picks)))
if len(picks) == 1:
    axes = [axes]
for ax, r in zip(axes, picks):
    ax.axis("off")
    txt = (
        f"题目：{wrap(r['q'])}\n\n"
        f"正确答案：{r['truth']}\n\n"
        f"① 基座模型（未训练）→ 回答：{wrap(str(r['base_pred']), 70)}   [错误]\n\n"
        f"② Verl GRPO 最优 checkpoint → 回答：{wrap(str(r['best_pred']), 70)}   [正确]\n\n"
        f"→ 经过 27 分钟 GRPO 训练，模型学会了正确求解该题（学习前错误 → 学习后正确）。"
    )
    ax.text(0.01, 0.97, txt, va="top", ha="left", fontsize=10.5, family="Microsoft YaHei",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f4faf4", edgecolor="#54a24b"))
fig.suptitle("最优 checkpoint 效果展示：基座模型 vs Verl GRPO（GSM8K）", fontsize=14, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(HERE, "fig_case_study.png"), dpi=150)
plt.close(fig)

# save case study rows for the paper table
paper_rows = []
for r in picks:
    paper_rows.append({
        "question": r["q"][:90] + ("..." if len(r["q"]) > 90 else ""),
        "truth": r["truth"],
        "base_pred": str(r["base_pred"])[:80],
        "best_pred": str(r["best_pred"])[:80],
    })
with open(os.path.join(HERE, "case_study.json"), "w", encoding="utf-8") as f:
    json.dump({"learned": len(learned), "regressed": len(regressed), "examples": paper_rows}, f, ensure_ascii=False, indent=2)
print("figures saved:", [f for f in os.listdir(HERE) if f.endswith(".png")])
