"""Build a fully self-contained showcase/index.html (data embedded, no fetch)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "showcase_data.json"), encoding="utf-8"))
data_json = json.dumps(data, ensure_ascii=False)

html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MathQwen — Qwen3-0.6B 数学推理强化训练最优 checkpoint 效果展示</title>
<style>
  :root { --green:#1a7f37; --green-bg:#eef6ef; --blue:#2e86de; --red:#b03a2e; --orange:#e67e22; }
  * { box-sizing: border-box; }
  body { font-family:"Microsoft YaHei","PingFang SC",sans-serif; margin:0; background:#f2f5f9; color:#222; }
  .wrap { max-width:1080px; margin:0 auto; padding:28px 22px 80px; }
  h1 { font-size:26px; border-bottom:3px solid var(--green); padding-bottom:10px; margin-bottom:6px; }
  .sub { color:#666; font-size:14px; margin-bottom:22px; }
  h2 { font-size:20px; margin:52px 0 12px; color:#173f25; display:flex; align-items:center; gap:8px; }
  h2::before { content:""; width:9px; height:21px; background:var(--green); border-radius:3px; display:inline-block; }
  .card { background:#fff; border-radius:12px; box-shadow:0 2px 10px rgba(0,0,0,.08); padding:18px; margin:12px 0; }
  .note { color:#555; font-size:13.5px; margin:10px 2px; line-height:1.75; }
  img { max-width:100%; height:auto; border-radius:8px; display:block; margin:0 auto; }
  table { border-collapse:collapse; width:100%; font-size:12px; table-layout:fixed; margin-top:10px; }
  th, td { border:1px solid #dde3e9; padding:7px 8px; text-align:left; vertical-align:top; overflow-wrap:break-word; word-break:break-word; }
  th { background:var(--green-bg); position:sticky; top:0; }
  th:nth-child(1){width:90px;} th:nth-child(2){width:30%;} th:nth-child(3){width:12%;}
  th:nth-child(4){width:24%;} th:nth-child(5){width:24%;}
  .ok { color:var(--green); font-weight:bold; }
  .bad { color:var(--red); font-weight:bold; }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(155px,1fr)); gap:14px; margin:26px 0 6px; }
  .kpi { background:var(--green-bg); border-radius:12px; padding:15px 10px; text-align:center; border:1px solid #d8ead9; }
  .kpi .num { font-size:27px; font-weight:bold; color:var(--green); line-height:1.2; }
  .kpi .lab { font-size:12px; color:#444; margin-top:6px; }
  .kpi.alt { background:#eef3fb; border-color:#d4e2f5; } .kpi.alt .num { color:var(--blue); }
  .kpi.warn { background:#fdf3e7; border-color:#f2ddc0; } .kpi.warn .num { color:var(--orange); }
  .tag { display:inline-block; padding:2px 9px; border-radius:20px; font-size:11px; font-weight:bold; white-space:nowrap; }
  .tag.learn { background:#e3f1fd; color:#1c5fa8; }
  .tag.keep { background:var(--green-bg); color:var(--green); }
  .tag.hard { background:#fbe9e7; color:var(--red); }
  .tag.reg  { background:#fdf3e7; color:var(--orange); }
  .two { display:grid; grid-template-columns:1fr 1fr; gap:16px; align-items:start; }
  @media (max-width:820px){ .two{grid-template-columns:1fr;} }
  code { background:#f0f0f0; padding:1px 5px; border-radius:4px; }
  .footer { margin-top:40px; color:#777; font-size:13px; }
  .scroll { max-height:560px; overflow:auto; }
</style>
</head>
<body>
<div class="wrap">
  <h1>MathQwen · Qwen3-0.6B 数学推理强化训练最优 checkpoint 效果展示</h1>
  <div class="sub">任务：GSM8K 数学推理 GRPO · 模型：Qwen3-0.6B（小参数）· 硬件：双卡 RTX 5090（sm_120）·
  最佳训练栈：Verl（FSDP 全参 + vLLM）· 起点：hello-agents 第 11 章案例</div>

  <div class="kpis">
    <div class="kpi"><div class="num">68.8%</div><div class="lab">测试集准确率（500 题）</div></div>
    <div class="kpi alt"><div class="num">+26.6pp</div><div class="lab">相对基座（42.2%）提升</div></div>
    <div class="kpi"><div class="num">147</div><div class="lab">基座错 → 训练对（学习收益）</div></div>
    <div class="kpi warn"><div class="num">仅 14</div><div class="lab">训练后退化题数</div></div>
    <div class="kpi alt"><div class="num">304.6→199.6</div><div class="lab">平均响应长度 (token)</div></div>
    <div class="kpi"><div class="num">27 min</div><div class="lab">训练时长（45 步）</div></div>
  </div>

  <h2>一、总体对比：四套训练栈</h2>
  <div class="card"><img src="fig_framework_compare.png" alt="framework comparison"></div>
  <div class="note">同一 Qwen3-0.6B 小参数模型、同一数据/奖励/评估口径。Verl（FSDP+vLLM）以 27 分钟
  达到 68.8%，显著高于 TRL 系 LoRA（46.8%）与 Megatron 全参（52.6%）。</div>

  <h2>二、训练效果的多维证据</h2>
  <div class="two">
    <div class="card"><img src="fig_transition.png" alt="transition matrix"></div>
    <div class="card"><img src="fig_improvement.png" alt="improvement curve"></div>
  </div>
  <div class="note">左：500 题正确性迁移矩阵——训练把 <b>147 道</b>原本错误的题变成正确，只把 14 道
  原本正确的题弄错（噪声），净增 133 道正确题；右：逐题累计正确曲线显示训练带来的差距持续扩大。</div>

  <h2>三、训练过程曲线（Verl）</h2>
  <div class="card"><img src="fig_verl_curve.png" alt="verl training curves"></div>
  <div class="note">验证集准确率 18.6% → 68.6% 单调上升；平均奖励同步上涨；平均响应长度波动后收敛
  （最终评估 199.6 token，推理更聚焦）。全程无策略坍塌。</div>

  <h2>四、样例画廊：基座 vs 最优 checkpoint</h2>
  <div class="card"><img src="fig_cases_success.png" alt="success cases"></div>
  <div class="card"><img src="fig_cases_other.png" alt="other cases"></div>
  <div class="note">上：6 个“学习收益”样例（基座答错 → 训练后答对）；下：6 个多角度样例——
  保持正确（训练未破坏已有能力）、仍然错误（困难题）、少量退化（诚实展示训练噪声）。</div>

  <h2>五、完整样例表（14 例）</h2>
  <div class="card scroll">
    <table>
      <thead><tr><th>类别</th><th>题目</th><th>正确答案</th><th>基座回答</th><th>训练后回答</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>

  <div class="footer">
    完整实验、消融、日志与论文见仓库根目录（README / paper/paper.pdf）；所有训练曲线同步于
    wandb <code>10pi-fudan-university-school-of-management/agenticrl</code>；
    本页图片由 <code>showcase/make_showcase_v2.py</code> 生成，页面为自包含静态文件。
  </div>
</div>

<script>
const DATA = __DATA__;
const tagMap = {'学习收益':'learn','保持正确':'keep','仍然错误':'hard','退化':'reg'};
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const tb = document.getElementById('tbody');
DATA.examples.forEach(e => {
  const tr = document.createElement('tr');
  tr.innerHTML = `<td><span class="tag ${tagMap[e.tag]||'learn'}">${esc(e.tag)}</span></td>
    <td>${esc(e.question)}</td><td>${esc(e.truth)}</td>
    <td>${esc(e.base_pred)} <span class="${e.base_ok?'ok':'bad'}">[${e.base_ok?'正确':'错误'}]</span></td>
    <td>${esc(e.best_pred)} <span class="${e.best_ok?'ok':'bad'}">[${e.best_ok?'正确':'错误'}]</span></td>`;
  tb.appendChild(tr);
});
</script>
</body>
</html>
"""

html = html.replace("__DATA__", data_json)
with open(os.path.join(HERE, "index.html"), "w", encoding="utf-8") as f:
    f.write(html)
print("index.html written,", len(html), "bytes")
