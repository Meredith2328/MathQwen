# 实验二：Agent 能力摸高 —— 多轮工具调用智能体（Qwen3-0.6B）

> 与实验一（GSM8K 数学推理 GRPO，四训练栈对比）互补：本实验聚焦 **Agentic RL 的多轮工具调用能力**，
> 以 Qwen3-0.6B 为基座，在双卡 RTX 5090 上完成 SFT 预热 → 带过程奖励的 GRPO 全流程，
> 并围绕任务难度、奖励设计、初始化与探索策略做消融。

## 1. 任务基准（全部为“必须调用工具”的合成任务，训练/测试数字不重叠）

| 基准 | 描述 | 工具调用次数 | 训练/测试 |
|---|---|---|---|
| Easy | 单条 5–9 位数字四则表达式 | 1 | 300 / 100 |
| Multi-step | 2–3 步链（先乘后加/减、双积求和） | 2–3 | 400 / 120 |
| Hard | 4–5 步链、3–4 积求和 | 4–5 | 400 / 120 |
| Long-chain | 6–8 步链、5–6 积求和 | 6–8 | 400 / 120 |
| Multi-tool | 汇率换算+计算、单位链、百分比乘积等 | 2（跨工具） | 320 / 100 |
| Planning | 目标导向场景（账单分摊、往返汇率、单位链、积和换算、税后换算） | 2–4（跨工具） | 400 / 120 |
| 12-工具迁移 | Hello-Agents 风格 12 工具选择 | 1 | – / 150 |

## 2. 训练方法

1. **SFT 预热**：模板化专家轨迹（每步 `<tool_call>` + `<tool_response>` + 最终答案），
   LoRA r=16/α=32，lr=1e-4，3–4 epochs，`completion_only_loss=True`，`tools` 列显式传入工具 schema。
2. **GRPO（TRL 1.9.2 + tools）**：G=16，temperature=1.2，top-p=0.95，β=0.01，lr=5e-6，
   100 步，`max_completion_length`=1024/1536，`max_tool_calling_iterations`=8，双卡 DDP。
3. **过程奖励**：`r = 0.1·[合法工具调用] + 0.6·(正确步骤数/总步数) + 0.3·[最终答案正确]`，
   正确步骤按“执行该工具调用所得输出 == 参考步骤值”判定。

### 关键工程修复（重要经验）
- TRL 工具循环把完成输出解析为结构化消息：工具调用在 assistant 消息的 `tool_calls` 字段（`content` 为空），
  奖励函数必须读取结构化字段而非 `<tool_call>` 纯文本，否则奖励永远看不到工具调用（首版 GRPO 奖励卡在 0.3）。
- SFT 预热后模型熵极低（≈0.002），temperature=0.9 时组内 16 条采样近乎相同、优势为 0；
  需要 temperature=1.2 + top-p=0.95 恢复组内多样性（奖励 std 0 → 0.2–0.36）。
- 批量评估必须 `padding_side="left"`：右填充会使短样本解码起点偏移，输出完全乱码
  （工具调用率从 78% 跌到 26%）。

## 3. 结果（greedy 解码）

| 模型 | Easy | Multi-step | Hard | Long-chain | Multi-tool | Planning | 12-工具迁移 |
|---|---|---|---|---|---|---|---|
| 基座 Qwen3-0.6B | 59.0% | 5.8% | 0.0% | 0.0% | 2.0% | 4.2% | 36.7% |
| GRPO v1（冷启动·稀疏·60步） | 55.0% | – | – | – | – | – | – |
| SFT 预热（Easy+Multi） | 100% | 100% | 65.8% | – | – | – | 38.0% |
| SFT→GRPO（过程奖励·Multi） | 100% | 100% | 65.8% | – | – | – | 38.0% |
| SFT 预热（Hard） | – | – | 98.3% | – | – | – | – |
| SFT→GRPO（过程奖励·Hard） | – | – | 98.3% | – | – | – | – |
| SFT 预热（Long-chain） | – | – | – | 98.3% | – | – | – |
| SFT→GRPO（过程奖励·Long-chain） | – | – | – | 98.3% | – | – | – |
| SFT 预热（Multi-tool） | – | – | – | – | 99.0% | – | – |
| SFT→GRPO（过程奖励·Multi-tool） | – | – | – | – | 99.0% | – | – |
| SFT 预热（Planning） | – | – | – | – | – | 97.5% | – |
| SFT→GRPO（过程奖励·Planning） | – | – | – | – | – | 97.5% | – |

主要发现：
1. 格式不是瓶颈，**循环才是**：基座 Easy 已有 78% 工具调用率，但 Multi-step 仅 5.8% 最终正确率；
   SFT 预热后 Easy/Multi-step 均达 100%。
2. 难度递进有效：4–5 步 Hard 上，2–3 步数据训练的模型仅 65.8%（步骤正确率 92.8%）；
   6–8 步 Long-chain 上基座 0%（步骤 18.7%），SFT/GRPO 达 98.3%。
3. 目标导向规划需要专门教学：Planning 上基座工具调用率仅 16.7%（不会自主选工具）、
   正确率 4.2%；SFT/GRPO 达 97.5%，学会“先税后汇再分摊”等顺序。
4. 能力专化：工具智能体训练未提升 12 工具选择的参数全对率（36.7%→38.0%）。

## 4. 消融（Hard 基准）

| 变体 | 初始化 | 奖励 | 结果 |
|---|---|---|---|
| GRPO outcome | SFT_hard | 仅结果（1/0） | Hard 98.3%（步骤 0.998） |
| GRPO cold-start | 基座 | 过程+结果 | Hard 0.0%（30 步，步骤 0.309） |

消融结论：SFT 饱和时过程/结果奖励最终差异不显著；初始化差异巨大——
冷启动 GRPO 30 步后 Hard 仍为 0%，证明**监督预热是小模型 Agentic RL 生效的前提**。

## 4.5 链长上限探索（稳定天花板）

扫长测试集：链长 6/8/10/12/16/20/22/24/26/28 × 15 条 + 6/8/10/12 项积和 × 15 条。
四组训练分布（各 500 条）在同一测试上的最终答案正确率：

| 训练分布 | 8 步 | 12 步 | 16 步 | 20 步 | 24 步 | 28 步 |
|---|---|---|---|---|---|---|
| SFT/GRPO 6–8 步 | 100% | 26.7% | 20.0% | 0% | 0% | – |
| SFT/GRPO 4–14 步 | 100% | 100% | 26.7% | 6.7% | 0% | – |
| SFT/GRPO 8–20 步 | 100% | 100% | 93.3% | 93.3% | 0% | – |
| SFT/GRPO 16–28 步 | 66.7% | 86.7% | 100% | 100% | 86.7% | 80.0% |

**结论**：
1. 稳定链路上限 ≈ 训练分布最长区间（10 → 12 → 20 → 26–28 步）；
2. 所有模型在“训练最大步数 + 2~4”处断崖——0.6B 没学到长度无关的循环；
3. GRPO 与 SFT 曲线完全重合——上限是数据分布属性而非 RL 算法属性；
4. 训练分布右移会牺牲短链（16–28 步模型在 8 步只有 66.7%）——需要覆盖式混合分布。

模型：`agent_sft_mixed/agent_grpo_mixed`（4–14 步）、`agent_sft_long_mixed/agent_grpo_long_mixed`
（8–20 步）、`agent_sft_28/agent_grpo_28`（16–28 步）。结果 JSON：`results/agent_math/eval_ceil_*.json`、
`ceiling_analysis.json`；图表：`showcase_agentic/fig_ceiling.png`。

## 4.6 兼顾长链与短链（覆盖式分布 + 长度提示）

两个互补手段：
1. **覆盖式平衡训练**（`train_balanced.jsonl`，链 4–28 步每档 20 条 + 积和 4–16 项每档 20 条，
   共 640 条；模型 `agent_sft_balanced/agent_grpo_balanced`）：短链完全恢复（8/12 步 100%），
   长链保持（20 步 93.3%、26–28 步 73–80%），综合 0.890。
2. **长度提示**（`step400_agent_eval_v2.py --length-hint`，提示“本题恰好 N 个计算步骤”，零训练成本）：
   只练长链模型薄弱长度 0.800 → 0.960（8 步 60% → 100%）；平衡模型 + 提示 = **全长度 96.7%**
   （6–22 步 100%，24/28 步 86.7%）。

结论：**覆盖式平衡训练解决分布偏斜，长度提示以零成本把 4–28 步全部推到 87–100%**——
0.6B 模型需要“训练分布覆盖 + 显式长度锚定”才能发挥接近长度无关的循环能力。

结果 JSON：`results/agent_math/eval_hint_*.json`、`eval_ceil_grpo_balanced.json`、
`eval_ceil_grpo_balanced_hint.json`。

## 6. 运行环境（新双卡 5090 重建记录）

| 项 | 值 |
|---|---|
| 硬件 | 2× RTX 5090（32 GB, sm_120），28 核 CPU，~240 GB 内存 |
| 系统 | Ubuntu 22.04；数据云盘挂载 /mnt/data |
| 环境 | `/mnt/data/envs/ds`：Python 3.10.20，torch 2.9.0+cu128，transformers 5.14.1，TRL 1.9.2（含 tools patch），peft 0.20.0，accelerate 1.14.0 |
| 关键 patch | TRL `grpo_trainer.py` 工具循环（纯文本完成→消息结构、Qwen3 `<|im_end|>` 后缀）；无 flash-attn/vLLM |
| 模型缓存 | `/mnt/data/models/Qwen3-0.6B`（HF 离线） |
| 启动方式 | `accelerate launch --num_processes 2`（GRPO）；`python`（SFT）；`setsid nohup ... < /dev/null &` 防断连 |

## 5. 复现

```bash
# 数据生成
/mnt/data/envs/ds/bin/python /mnt/data/scripts/step403_gen_multistep.py      # multi-step
/mnt/data/envs/ds/bin/python /mnt/data/scripts/step413_gen_hard_multistep.py  # hard
/mnt/data/envs/ds/bin/python /mnt/data/scripts/step421_gen_multitool.py       # multi-tool
# SFT
/mnt/data/envs/ds/bin/python /mnt/data/scripts/step404_sft_multistep.py --multi <data> --out <dir> ...
# GRPO（双卡）
accelerate launch --num_processes 2 /mnt/data/scripts/step405_grpo_multistep.py --init-adapter <sft> ...
# 评估
/mnt/data/envs/ds/bin/python /mnt/data/scripts/step400_agent_eval_v2.py --task calc|multitool|toolcall2 ...
```

## 7. MultiApp-Agent：跨应用长程工具基准（Toolathlon 方法论）

目标：检验 Qwen3-0.6B 在“多应用、多工具、长程规划”上能否接近真实 Agent 基准（Toolathlon 70.3% 等），
并保证提升来自真实工具调用/规划而非数据泄露。官方 Toolathlon 依赖 Docker/MCP/真实账号，无法在 2×5090
环境复现，故按方法学等价构造 MultiApp-Agent（9 个模拟应用 / 47 工具 / 120 测试任务，执行式验证）。

### 7.1 防泄露设计（三层）
- 应用级保留：`web` 应用（web_search/get_webpage）只出现在测试集 schema 与任务中，训练完全不可见；
- 模板级保留：测试模板 H1–H6 与训练模板无一对应用例复用，H3–H6 是训练应用的新组合；
- 数值级保留：每个实例数值/文件名/主题由独立种子生成，train/test 不重叠。

### 7.2 数据
- 训练：18 类模板 × 32 = 576 条（4–7 专家步骤，横跨 2–4 个应用）；测试：6 类 × 20 = 120 条（5–8 步）。
- 自检：每条专家轨迹重放必须通过执行式验证器（`step500_ma_bench.py --selfcheck-only`）。

### 7.3 结果（120 条测试，greedy 交互式工具循环）
| 模型 | 通过率 | 步骤准确率 | 参数准确率 | 精确计划 | 平均调用 | 执行错误 |
|---|---|---|---|---|---|---|
| 基座 Qwen3-0.6B | 10.8% | 53.2% | 31.0% | 18.3% | 4.8 | 20 |
| SFT 预热（576 条） | 2.5% | 6.6% | 6.0% | 0.0% | 7.3 | 221 |
| SFT→GRPO（修复保存后） | **12.5%** | 49.0% | 29.2% | 15.0% | 5.2 | **12** |

分组：web 保留应用 0%（所有模型，诚实负结果）；新组合 H3–H6：base 16.3% → GRPO 18.8%。
pass@3（temperature=0.9，3 次采样）：整体 16.7%，新组合 25.0%，web 保留应用仍 0.0%。
结论：采样能放大已有能力（部分模板），但无法凭空获得从未见过的应用语义，且对需要精确数值串接的
模板（multi_app_plan 75%→60%）有反效果，greedy 更稳。

### 7.4 关键工程发现：TRL 1.9 “ref adapter” 续训陷阱
- 现象：`PeftModel.from_pretrained` 加载已有 adapter 后跑 GRPO（β≠0），训练日志 loss/grad_norm 正常，
  但保存的 adapter 与初始 adapter **字节级一致**（md5 相同）——梯度更新未落到最终保存的 `default` adapter。
- 修复：`warm.merge_and_unload()` 把预热 adapter 合入基座，再新建干净 LoRA 训练（参考策略=合并后的 SFT）。
- 验证：修复后用 2 步 smoke test 确认保存哈希变化；正式 45 步 GRPO 保存哈希 `d963a6e6...` ≠ 初始 `7fe934b8...`。
- 影响：这也回溯解释了早期“SFT→GRPO 结果与 SFT 几乎相同”的现象。

### 7.5 复现（远端 /mnt/data）
```bash
bash /mnt/data/scripts/step520_ma_data.sh                    # 数据生成 + 自检
bash /mnt/data/scripts/step521_ma_base_eval.sh               # 基座基线（双卡分片）
bash /mnt/data/scripts/step522_ma_sft.sh                     # SFT 预热（LoRA，3 epoch，576 条）
bash /mnt/data/scripts/step523_ma_eval_sft.sh                # SFT 评估
bash /mnt/data/scripts/step532_ma_grpo_cont.sh <sft> <out> 45 29543 1.0  # GRPO（merge 修复版）
bash /mnt/data/scripts/step531_ma_eval_ckpt.sh <grpo> grpo_final        # GRPO 评估
/mnt/data/envs/ds/bin/python /mnt/data/scripts/step526_ma_merge.py --shards <s0> <s1> --out <merged>
/mnt/data/envs/ds/bin/python /mnt/data/scripts/step504_ma_analyze.py --wandb   # 图表 + wandb
```
产物：`/mnt/data/projects/chap11/ma_bench/{data,models,results,analysis}`；
备份：`/mnt/data/backups/ma_bench_*.tar.gz`；wandb run：`ma_benchmark_final`（项目 agenticrl）。

## 8. 全量审计与结论修正（2026-08-07）

### 8.1 审计方法
对远端 `agent_math/models/` 全部 adapter 做 md5 比对（GRPO 产物 vs 其 SFT 初始化）。

### 8.2 审计结果：早期 “SFT→GRPO” 全部为 no-op

| GRPO 产物 | SFT 初始化 | md5 |
|---|---|---|
| agent_grpo_hard / longchain / multitool / planning / multistep / 28 / balanced / hard_outcome / multitool_v1_buggy / long_mixed / mixed | 对应 SFT | **全部逐字节相同** |

根因：TRL 1.9.2 `PeftModel.from_pretrained` 续训 GRPO（β≠0）时新增 ``ref'' adapter，
训练日志正常但保存权重不更新（见 §7.4）。仅冷启动（fresh LoRA）路径真正训练过。

### 8.3 修复后复跑（Hard，4–5 步链，测试 120 条）

| 模型 | 单调用评测器 | 多调用评测器 | 备注 |
|---|---|---|---|
| SFT（agent_sft_hard） | **98.3%** | 66.7%（max-new 384）/ 55%（max-new 512） | 单调用格式与其训练一致 |
| SFT→GRPO 过程奖励（修复后，60 步 β=0.01） | 3.3% | 2.5%（384） | 平均调用 1.4，退化为“一次调用+叙述” |
| SFT→GRPO 过程奖励（修复后，20/60 步 β=0.05） | 2.5%/4.2% | – | 更强 KL 无法挽救 |
| SFT→GRPO 仅结果奖励（修复后，30 步 β=0.05） | – | 0.8% | 更差 |

**修正结论**：旧论文/README 中“SFT→GRPO 达 98.3%/99%/97.5%”是保存 bug 的产物（实际为 SFT）；
修复后的真实 GRPO 在 SFT 已饱和的任务上**显著退化**（Hard ≤3.3%）。MultiApp 基准上
（SFT 仅 2.5%、远未饱和）修复后 GRPO 反而从 2.5% 提升到 12.5%——RL 增益依赖
“SFT 未饱和”的分布，对已饱和分布是破坏性的。

### 8.4 评测器格式对齐
TRL 原生工具 rollout 支持一条回复多个 `<tool_call>`；旧评测器（step400）每轮只执行
第一个调用，会低估批量调用模型。多调用评测器见 `remote/step482_eval_multicall.py`。

### 8.5 MultiApp web 可学习性（正对照）
- SFT（web 入训练，64 条 web 样本 + 576 条常规）：测试 web 保留应用仍 0%，
  平均调用 17.6、错误 176——SFT 风格模型在交互循环中即使见过 web 也学不会；
- GRPO + web 入训练（修复版，45 步，adapter 哈希 69a540e4… ≠ 初始）：测试 web 保留应用
  仍 0%，但工具选择准确率 84.5%、web_research 精确计划率 65%；
- **结论（P1-1 关闭）**：两条正对照失败模式一致——把 URL 当正文传给 extract_numbers，
  不读取 get_webpage 返回内容。web 0% 的根因是**工具结果接地（tool-output grounding）**
  能力缺失，而非任务不可学或零样本迁移；下一步应针对“引用工具返回片段”设计奖励/数据。

### 8.6 状态
| 编号 | 问题 | 状态 |
|---|---|---|
| P0-1 | GRPO no-op | 已定位+修复；Hard 复跑完成（破坏性结论）；Multi-step 复跑待跑 |
| P1-1 | MultiApp web 可学习性 | SFT 负结果完成；GRPO 正对照运行中 |
| P1-3 | GSM8K pass@k | 待 Verl checkpoint（当前远端无缓存） |
| P1-4 | seed 方差 | 视额度 |
