"""Richer showcase: transition matrix, improvement curve, training curves, case gallery."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


base = load(os.path.join(RESULTS, "original", "baseline_eval.json"))
best = load(os.path.join(RESULTS, "verl", "canonical_eval.json"))
bmap = {s["question"]: s for s in base["per_sample"]}

rows = []
for s in best["per_sample"]:
    b = bmap.get(s["question"])
    if b is None:
        continue
    rows.append(
        {
            "q": s["question"],
            "truth": s["truth"],
            "base_pred": b["pred"],
            "base_ok": bool(b["correct"]),
            "best_pred": s["pred"],
            "best_ok": bool(s["correct"]),
            "idx": len(rows),
        }
    )

# ---------------- transition counts ----------------
rr = sum(1 for r in rows if r["base_ok"] and r["best_ok"])
rw = sum(1 for r in rows if r["base_ok"] and not r["best_ok"])
wr = sum(1 for r in rows if not r["base_ok"] and r["best_ok"])
ww = sum(1 for r in rows if not r["base_ok"] and not r["best_ok"])
n = len(rows)

# ---------------- fig 1: framework comparison ----------------
accs = [
    ("基线", 42.2),
    ("HelloAgents\nSFT", 57.0),
    ("HelloAgents\nGRPO\n(默认)", 2.4),
    ("DeepSpeed\nGRPO", 46.8),
    ("Megatron\nGRPO", 52.6),
    ("Verl\nGRPO", 68.8),
]
names = [a[0] for a in accs]
vals = [a[1] for a in accs]
colors = ["#9aa5b1", "#f0b429", "#d64545", "#4c78a8", "#72b7b2", "#54a24b"]
fig, ax = plt.subplots(figsize=(10, 5.2))
bars = ax.bar(names, vals, color=colors, edgecolor="black", linewidth=0.5, width=0.62)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=10.5, fontweight="bold")
ax.axhline(42.2, color="#333", ls="--", lw=1, alpha=0.7)
ax.text(5.55, 43.2, "基线 42.2%", fontsize=9, color="#333")
ax.set_ylim(0, 80)
ax.set_ylabel("GSM8K test 准确率 (%)", fontsize=12)
ax.set_title("四框架 GSM8K GRPO 对比（Qwen3-0.6B，500 题 greedy）", fontsize=13, pad=12)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_framework_compare.png"), dpi=160)
plt.close(fig)

# ---------------- fig 2: training curves (acc / reward / length) ----------------
tc = load(os.path.join(HERE, "verl_train_curve.json"))
steps = [r["step"] for r in tc]
lengths = [r.get("len") for r in tc]
rewards = [r.get("reward") for r in tc]
val_steps = [0, 12, 24, 36, 45]
val_acc = [0.186, 0.384, 0.604, 0.672, 0.686]

fig, axes = plt.subplots(3, 1, figsize=(9.5, 9.2), sharex=True)
axes[0].plot(steps, lengths, "-", color="#4c78a8", lw=2)
axes[0].set_ylabel("平均响应长度 (token)", fontsize=11)
axes[0].set_title("Verl GRPO 训练过程（45 步 / 27 min）", fontsize=13, pad=10)
axes[0].grid(alpha=0.3)
axes[1].plot(steps, rewards, "-", color="#f0b429", lw=2)
axes[1].set_ylabel("平均奖励", fontsize=11)
axes[1].grid(alpha=0.3)
axes[2].plot(val_steps, val_acc, "o-", color="#54a24b", lw=2.2, ms=7)
for s, a in zip(val_steps, val_acc):
    axes[2].annotate(f"{a:.3f}", (s, a), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
axes[2].axhline(0.688, color="#c0392b", ls="--", lw=1)
axes[2].text(30.5, 0.70, "测试集 68.8%", fontsize=9.5, color="#c0392b")
axes[2].set_ylabel("验证集准确率", fontsize=11)
axes[2].set_xlabel("训练步 (global step)", fontsize=11)
axes[2].set_ylim(0.1, 0.8)
axes[2].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_verl_curve.png"), dpi=160)
plt.close(fig)

# ---------------- fig 3: transition matrix ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.05, 1]})
ax = axes[0]
mat = np.array([[rr, rw], [wr, ww]])
im = ax.imshow(mat, cmap="YlGn", vmin=0, vmax=max(mat.max(), 1))
labels = [["都正确", "退化\n(基座对→训练错)"], ["学习\n(基座错→训练对)", "都错误"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{mat[i, j]}\n({mat[i, j] / n * 100:.0f}%)", ha="center", va="center",
                fontsize=13, fontweight="bold")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["训练后正确", "训练后错误"], fontsize=11)
ax.set_yticklabels(["基座正确", "基座错误"], fontsize=11)
ax.set_title("500 题正确性迁移矩阵", fontsize=12, pad=10)
for i in range(2):
    ax.text(-0.55, i, "基座正确" if i == 0 else "基座错误", fontsize=11, ha="right", va="center", color="#444")
ax.set_xticklabels(["训练后正确", "训练后错误"], fontsize=11)

ax2 = axes[1]
cats = ["都正确", "学习收益\n(错→对)", "退化\n(对→错)", "都错误"]
vals2 = [rr, wr, rw, ww]
cols2 = ["#54a24b", "#2e86de", "#e67e22", "#b03a2e"]
ax2.barh(cats, vals2, color=cols2, edgecolor="black", linewidth=0.5, height=0.55)
for y, v in enumerate(vals2):
    ax2.text(v + 3, y, f"{v}  ({v / n * 100:.0f}%)", va="center", fontsize=11, fontweight="bold")
ax2.set_xlim(0, n * 0.62)
ax2.set_title("四类别的题数分布", fontsize=12, pad=10)
ax2.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_transition.png"), dpi=160)
plt.close(fig)

# ---------------- fig 4: cumulative correct (improvement gap) ----------------
base_cum = np.cumsum([1 if r["base_ok"] else 0 for r in rows])
best_cum = np.cumsum([1 if r["best_ok"] else 0 for r in rows])
x = np.arange(1, n + 1)
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.plot(x, base_cum, "-", color="#9aa5b1", lw=2, label=f"基座模型（共 {int(base_cum[-1])} 题正确）")
ax.plot(x, best_cum, "-", color="#54a24b", lw=2.4, label=f"Verl GRPO 最优 checkpoint（共 {int(best_cum[-1])} 题正确）")
ax.fill_between(x, base_cum, best_cum, color="#54a24b", alpha=0.12)
ax.annotate(f"净增 {int(best_cum[-1] - base_cum[-1])} 题", xy=(n, best_cum[-1]),
            xytext=(n * 0.55, best_cum[-1] - 40), fontsize=12, fontweight="bold", color="#1a7f37",
            arrowprops=dict(arrowstyle="->", color="#1a7f37"))
ax.set_xlabel("题目序号（按测试集顺序）", fontsize=12)
ax.set_ylabel("累计答对题数", fontsize=12)
ax.set_title("逐题累计正确曲线：训练带来的差距持续扩大", fontsize=13, pad=12)
ax.legend(fontsize=11, loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_improvement.png"), dpi=160)
plt.close(fig)

# ---------------- case selection ----------------
learned = [r for r in rows if (not r["base_ok"]) and r["best_ok"]]
kept = [r for r in rows if r["base_ok"] and r["best_ok"]]
hard = [r for r in rows if (not r["base_ok"]) and (not r["best_ok"])]
regress = [r for r in rows if r["base_ok"] and (not r["best_ok"])]


def spread(lst, k):
    if not lst:
        return []
    idx = np.linspace(0, len(lst) - 1, min(k, len(lst))).astype(int)
    return [lst[i] for i in idx]


success = spread(learned, 6)
keep_pick = spread(kept, 2)
hard_pick = spread(hard, 2)
reg_pick = spread(regress, 2)


def wrap(text, n=34):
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


def render_case(ax, r, tag, color):
    ax.axis("off")
    txt = (
        f"{tag}\n\n"
        f"题目：{wrap(r['q'])}\n\n"
        f"正确答案：{r['truth']}\n"
        f"基座回答：{wrap(str(r['base_pred']), 58)}   [{'正确' if r['base_ok'] else '错误'}]\n"
        f"训练后回答：{wrap(str(r['best_pred']), 58)}   [{'正确' if r['best_ok'] else '错误'}]"
    )
    ax.text(0.01, 0.97, txt, va="top", ha="left", fontsize=9.2,
            family="Microsoft YaHei",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f6fbf6", edgecolor=color))


# success cases figure
fig, axes = plt.subplots(3, 2, figsize=(12, 10.5))
for ax, r in zip(axes.flat, success):
    render_case(ax, r, f"案例：基座错误 → 训练后正确（{r['idx'] + 1}/500）", "#2e86de")
fig.suptitle("学习收益样例：基座模型答错、Verl GRPO 训练后答对（6 例）", fontsize=14, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.98])
fig.savefig(os.path.join(HERE, "fig_cases_success.png"), dpi=150)
plt.close(fig)

# other cases figure
fig, axes = plt.subplots(3, 2, figsize=(12, 10.5))
items = [("保持正确（训练未破坏已有能力）", r, "#54a24b") for r in keep_pick] + \
        [("仍然错误（困难题，模型未学会）", r, "#b03a2e") for r in hard_pick] + \
        [("退化案例（基座对→训练错，训练噪声）", r, "#e67e22") for r in reg_pick]
for ax, (tag, r, color) in zip(axes.flat, items):
    render_case(ax, r, f"{tag}（{r['idx'] + 1}/500）", color)
fig.suptitle("更多角度：保持正确 / 仍未学会 / 少量退化", fontsize=14, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.98])
fig.savefig(os.path.join(HERE, "fig_cases_other.png"), dpi=150)
plt.close(fig)

# full examples table (14 rows)
full = [("学习收益", r) for r in success] + \
       [("保持正确", r) for r in keep_pick] + \
       [("仍然错误", r) for r in hard_pick] + \
       [("退化", r) for r in reg_pick]
table_rows = []
for tag, r in full:
    table_rows.append(
        {
            "tag": tag,
            "question": r["q"],
            "truth": str(r["truth"]),
            "base_pred": str(r["base_pred"]),
            "base_ok": r["base_ok"],
            "best_pred": str(r["best_pred"]),
            "best_ok": r["best_ok"],
        }
    )

with open(os.path.join(HERE, "showcase_data.json"), "w", encoding="utf-8") as f:
    json.dump(
        {
            "n": n,
            "transition": {"rr": rr, "rw": rw, "wr": wr, "ww": ww},
            "base_acc": base["accuracy"],
            "best_acc": best["accuracy"],
            "base_len": base["avg_response_length"],
            "best_len": best["avg_response_length"],
            "examples": table_rows,
        },
        f,
        ensure_ascii=False,
        indent=1,
    )
print("transition:", {"rr": rr, "rw": rw, "wr": wr, "ww": ww})
print("figures:", sorted(f for f in os.listdir(HERE) if f.endswith(".png")))
