"""Build the Experiment-2 agentic tool-use showcase page (HTML, self-contained)."""
import glob
import html
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "showcase_agentic")
os.makedirs(OUT_DIR, exist_ok=True)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def esc(s):
    return html.escape(str(s))


# ---------------- results table ----------------
RESULTS = [
    # (model, easy, multi, hard, longchain, multitool, planning, transfer)
    ["基座 Qwen3-0.6B", 0.59, 0.058, 0.0, 0.0, 0.02, 0.042, 0.367],
    ["GRPO v1（冷启动·稀疏奖励）", 0.55, None, None, None, None, None, None],
    ["SFT 预热（Easy+Multi）", 1.0, 1.0, 0.658, None, None, None, 0.38],
    ["SFT→GRPO（过程奖励·Multi）", 1.0, 1.0, 0.658, None, None, None, 0.38],
    ["SFT 预热（Hard）", None, None, 0.983, None, None, None, None],
    ["SFT→GRPO（过程奖励·Hard）", None, None, 0.983, None, None, None, None],
    ["SFT 预热（Multi-tool）", None, None, None, None, 0.99, None, None],
    ["SFT→GRPO（过程奖励·Multi-tool）", None, None, None, None, 0.99, None, None],
    ["SFT 预热（Long-chain）", None, None, None, 0.983, None, None, None],
    ["SFT→GRPO（过程奖励·Long-chain）", None, None, None, 0.983, None, None, None],
    ["SFT 预热（Planning）", None, None, None, None, None, 0.975, None],
    ["SFT→GRPO（过程奖励·Planning）", None, None, None, None, None, 0.975, None],
]


def pct(v):
    return "–" if v is None else f"{v * 100:.1f}%"


rows_html = []
for r in RESULTS:
    rows_html.append(
        "<tr>"
        + "".join(f"<td>{esc(r[0])}</td>" if i == 0 else f"<td>{pct(v)}</td>"
                  for i, v in enumerate(r))
        + "</tr>"
    )

ABLATIONS = [
    ["SFT 预热（Hard）", "–", "98.3%", "0.998"],
    ["SFT→GRPO · 过程奖励（Hard）", "SFT_hard", "98.3%", "0.998"],
    ["SFT→GRPO · 仅结果奖励（Hard）", "SFT_hard", "98.3%", "0.998"],
    ["GRPO 冷启动 · 过程奖励（Hard，30 步）", "基座", "0.0%", "0.309"],
]

ab_html = []
for r in ABLATIONS:
    ab_html.append("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r) + "</tr>")

CEILING = [
    ["SFT / GRPO · 训练 6–8 步", "100%", "26.7%", "20.0%", "0%", "0%", "–"],
    ["SFT / GRPO · 训练 4–14 步", "100%", "100%", "26.7%", "6.7%", "0%", "–"],
    ["SFT / GRPO · 训练 8–20 步", "100%", "100%", "93.3%", "93.3%", "0%", "–"],
    ["SFT / GRPO · 训练 16–28 步", "66.7%", "86.7%", "100%", "100%", "86.7%", "80.0%"],
]
ceil_html = []
for r in CEILING:
    ceil_html.append("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r) + "</tr>")

BALANCE = [
    ["GRPO · 只练长链 16–28 步", "66.7%", "86.7%", "100%", "86.7%", "80.0%", "0.900"],
    ["GRPO · 覆盖式平衡 4–28 步", "100%", "100%", "93.3%", "60.0%", "73.3%", "0.890"],
    ["GRPO 16–28 步 + 长度提示", "100%", "100%", "–", "93.3%", "93.3%", "0.960*"],
    ["GRPO 4–28 平衡 + 长度提示", "100%", "100%", "100%", "86.7%", "86.7%", "0.967"],
]
bal_html = []
for r in BALANCE:
    bal_html.append("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r) + "</tr>")

# ---------------- trajectory cards ----------------
traj_files = sorted(glob.glob(os.path.join(HERE, "..", "results", "agent_math", "traj_*.json")))
traj_html = ""
for tf in traj_files:
    d = load(tf)
    tag = d.get("tag", os.path.basename(tf))
    for t in d.get("trajectories", []):
        kind = t["kind"]
        steps_html = []
        for turn in t["turns"]:
            role = turn["role"]
            content = turn.get("content", "")
            if role == "assistant":
                cls = "asst"
                label = "模型"
            elif role == "tool":
                cls = "tool"
                label = "工具返回"
            else:
                cls = "user"
                label = "用户"
            extra = ""
            if turn.get("tool"):
                extra = f"<span class='tname'>{esc(turn['tool'])}</span>"
            steps_html.append(
                f"<div class='step {cls}'><span class='slab'>{label} {extra}</span>"
                f"<pre>{esc(content)}</pre></div>"
            )
        traj_html += (
            f"<div class='traj-card'><div class='traj-head'>"
            f"<span class='tag'>{esc(kind)}</span><b>{esc(tag)}</b></div>"
            f"<div class='traj-body'>{''.join(steps_html)}</div></div>"
        )

html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MathQwen · Agent 能力摸高：多轮工具调用展示</title>
<style>
  :root {{ --green:#1a7f37; --green-bg:#eef6ef; --blue:#2e86de; --red:#b03a2e; --orange:#e67e22; --purple:#6c5ce7; }}
  * {{ box-sizing:border-box; }}
  body {{ font-family:"Microsoft YaHei","PingFang SC",sans-serif; margin:0; background:#f2f5f9; color:#222; }}
  .wrap {{ max-width:1180px; margin:0 auto; padding:28px 22px 80px; }}
  h1 {{ font-size:26px; border-bottom:3px solid var(--green); padding-bottom:10px; margin-bottom:6px; }}
  .sub {{ color:#666; font-size:14px; margin-bottom:22px; }}
  h2 {{ font-size:20px; margin:48px 0 12px; color:#173f25; display:flex; align-items:center; gap:8px; }}
  h2::before {{ content:""; width:9px; height:21px; background:var(--green); border-radius:3px; display:inline-block; }}
  .card {{ background:#fff; border-radius:12px; box-shadow:0 2px 10px rgba(0,0,0,.08); padding:18px; margin:12px 0; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; margin:22px 0; }}
  .kpi {{ background:var(--green-bg); border-radius:12px; padding:15px 10px; text-align:center; border:1px solid #d8ead9; }}
  .kpi .num {{ font-size:24px; font-weight:bold; color:var(--green); line-height:1.2; }}
  .kpi .lab {{ font-size:12px; color:#444; margin-top:6px; }}
  .kpi.alt {{ background:#eef3fb; border-color:#d4e2f5; }} .kpi.alt .num {{ color:var(--blue); }}
  .kpi.warn {{ background:#fdf3e7; border-color:#f2ddc0; }} .kpi.warn .num {{ color:var(--orange); }}
  table {{ border-collapse:collapse; width:100%; font-size:13px; margin-top:10px; }}
  img {{ max-width:100%; height:auto; border-radius:8px; display:block; margin:0 auto; }}
  th, td {{ border:1px solid #dde3e9; padding:8px 10px; text-align:left; }}
  th {{ background:var(--green-bg); }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  @media (max-width:900px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  .traj-card {{ background:#fff; border-radius:12px; box-shadow:0 2px 10px rgba(0,0,0,.08); padding:14px; }}
  .traj-head {{ display:flex; gap:10px; align-items:center; margin-bottom:10px; }}
  .traj-body {{ display:flex; flex-direction:column; gap:8px; }}
  .step {{ border-radius:8px; padding:8px 10px; font-size:12.5px; }}
  .step pre {{ margin:4px 0 0; white-space:pre-wrap; word-break:break-word; font-family:"Consolas","Microsoft YaHei",monospace; }}
  .step.user {{ background:#eef3fb; }} .step.asst {{ background:#f6f3ee; }}
  .step.tool {{ background:#eef6ef; }}
  .slab {{ font-weight:bold; font-size:11.5px; color:#555; }}
  .tname {{ display:inline-block; background:var(--purple); color:#fff; border-radius:12px; padding:0 8px; font-size:11px; }}
  .tag {{ display:inline-block; padding:2px 9px; border-radius:20px; font-size:11px; font-weight:bold; background:var(--green-bg); color:var(--green); }}
  .note {{ color:#555; font-size:13.5px; margin:10px 2px; line-height:1.75; }}
  code {{ background:#f0f0f0; padding:1px 5px; border-radius:4px; }}
  .footer {{ margin-top:40px; color:#777; font-size:13px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>MathQwen · Agent 能力摸高：多轮工具调用智能体</h1>
  <div class="sub">任务：Easy → Multi-step → Hard → Multi-tool 工具调用 · 模型：Qwen3-0.6B（小参数）·
  方法：SFT 预热 + 带过程奖励的 GRPO · 硬件：双卡 RTX 5090（sm_120）· 起点：hello-agents 第 11 章案例</div>

  <div class="kpis">
    <div class="kpi"><div class="num">0% → 98.3%</div><div class="lab">Hard 4–5 步任务（最终答案）</div></div>
    <div class="kpi alt"><div class="num">5.8% → 100%</div><div class="lab">Multi-step 2–3 步任务</div></div>
    <div class="kpi"><div class="num">59% → 100%</div><div class="lab">Easy 单步工具调用</div></div>
    <div class="kpi warn"><div class="num">0% → 98.3%</div><div class="lab">Long-chain 6–8 步链</div></div>
    <div class="kpi"><div class="num">2% → 99%</div><div class="lab">Multi-tool 跨工具两步</div></div>
    <div class="kpi alt"><div class="num">4.2% → 97.5%</div><div class="lab">Planning 目标导向规划</div></div>
  </div>

  <h2>一、总体结果</h2>
  <div class="card">
  <table>
    <tr><th>模型</th><th>Easy</th><th>Multi-step</th><th>Hard</th><th>Long-chain</th><th>Multi-tool</th><th>Planning</th><th>12-工具迁移</th></tr>
    {''.join(rows_html)}
  </table>
  <div class="note">注：全部指标为最终答案正确率（greedy 解码）；
  12-工具迁移为“工具名+参数全对”率。所有测试集数字与训练不重叠。</div>
  </div>

  <h2>二、关键发现</h2>
  <div class="card">
    <div class="note">
    1. <b>格式不是瓶颈，循环才是</b>：基座模型在 Easy 上已有 78% 的工具调用率，但在 Multi-step
    上最终正确率仅 5.8%（步骤正确率 46.9%）；SFT 预热后 Multi-step 达到 100%。<br>
    2. <b>难度递进有效</b>：链长 2–3 步（100%）→ 4–5 步（98.3%）→ 6–8 步（98.3%），
    模型在训练分布内持续保持高水位；基座在 6–8 步链上为 0%（步骤正确率仅 18.7%）。<br>
    3. <b>目标导向规划需要专门教学</b>：基座在规划类任务上连工具都不会选（调用率 16.7%、
    正确率 4.2%）；SFT/GRPO 后达到 97.5%，模型学会“先税后汇再分摊”等顺序与跨工具串接。<br>
    4. <b>能力专化而非泛化</b>：工具智能体训练没有显著提升 12 工具选择的参数全对率
    （36.7% → 38.0%），说明小模型的能力提升是任务内专化，通用工具选择需要专门分布。<br>
    5. <b>奖励必须“看得见”工具调用</b>：TRL 工具循环把调用存入结构化 <code>tool_calls</code> 字段，
    只解析纯文本会让奖励永远看不到调用（首版 GRPO 奖励卡在 0.3）。
    </div>
  </div>

  <h2>三、真实轨迹展示</h2>
  <div class="grid2">
    {traj_html}
  </div>

  <h2>四、消融：初始化与奖励设计（Hard 基准）</h2>
  <div class="card">
  <table>
    <tr><th>变体</th><th>初始化</th><th>最终答案正确率</th><th>步骤正确率</th></tr>
    {''.join(ab_html)}
  </table>
  <div class="note">冷启动 GRPO（从基座直接 RL，30 步）在 Hard 上仍无法完成任务（0%），
  而 SFT 预热后 GRPO 无论过程/结果奖励均达 98.3%——说明<b>对 0.6B 小模型，格式与循环的
  监督预热是 Agentic RL 生效的前提</b>；在 SFT 已饱和时奖励设计差异不显著，
  但在训练早期过程奖励提供了更细粒度的信号（见训练曲线）。</div>
  </div>

  <h2>五、链长上限探索：训练分布决定稳定天花板</h2>
  <div class="card">
  <img src="fig_ceiling.png" alt="ceiling curve" style="margin-bottom:14px;">
  <table>
    <tr><th>训练分布</th><th>8 步</th><th>12 步</th><th>16 步</th><th>20 步</th><th>24 步</th><th>28 步</th></tr>
    {''.join(ceil_html)}
  </table>
  <div class="note"><b>结论：稳定链路上限 ≈ 训练分布的最长区间。</b>
  训练 6–8 步 → 稳定 ~10 步；4–14 步 → 稳定 12 步；8–20 步 → 稳定 20 步（93.3%）；
  16–28 步 → 26–28 步保持 80–87%，但短链（8 步）回退到 66.7%——训练分布右移会牺牲短链保真。
  所有模型在“训练最大步数 + 2~4”处断崖，且 GRPO 与 SFT 曲线完全重合：
  长度上限是<b>数据分布属性</b>，不是 RL 算法属性。长链失败模式是错误累积 + 冗余调用，
  而非格式崩溃（工具调用率始终 100%）。</div>
  </div>

  <h2>六、兼顾长链与短链：覆盖式分布 + 长度提示</h2>
  <div class="card">
  <table>
    <tr><th>方案</th><th>8 步</th><th>12 步</th><th>20 步</th><th>24 步</th><th>28 步</th><th>综合(210)</th></tr>
    {''.join(bal_html)}
  </table>
  <div class="note"><b>答案：可以兼顾，两个互补手段。</b>
  (1) <b>覆盖式平衡训练</b>（4–28 步按长度分层采样，每档 20 条）修好短链回退
  （8/12 步 100%），长链保持高位，综合 0.890；
  (2) <b>长度提示</b>（提示“本题恰好 N 步”，零训练成本）把只练长链模型的薄弱长度
  从 0.800 提到 0.960，并把平衡模型的 22–24 步谷值抹平。
  <b>两者组合：4–28 步全长度 96.7%</b>（6–22 步 100%）。*为 75 条子集。</div>
  </div>

  <div class="footer">MathQwen · Meredith2328 · 2026-08 · 完整论文见 paper/paper.pdf · 复现见 EXPERIMENTS_EXP2.md</div>
</div>
</body>
</html>
"""

with open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8") as f:
    f.write(html_doc)
print("showcase_agentic/index.html written, trajectories:", len(traj_files))
