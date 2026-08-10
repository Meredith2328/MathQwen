# 实验缺口分析（2026-08-07 审计）

本文件记录对既有实验的全面审计：哪些结论不合理、哪些环节不完善，以及对应的补充实验与状态。

## 1. 审计方法

- **权重级审计**：对远端 `/mnt/data/projects/chap11/agent_math/models/` 下所有 adapter 做
  md5 哈希比对（GRPO 产物 vs 其 SFT 初始化）。
- **结果级审计**：核对 `results/` 下 eval JSON 与论文/README 表格数字的一致性。
- **完整性审计**：核对每个实验族的“数据 → 训练 → 评估 → 可视化”链路是否闭环。

## 2. 发现的问题（按严重程度排序）

### P0-1（已确认，修复中）：实验二全部 “SFT→GRPO” 实为 no-op

**证据**：以下 GRPO adapter 与对应 SFT 初始化**逐字节相同**（md5 完全一致）：

| GRPO 产物 | SFT 初始化 | md5 |
|---|---|---|
| agent_grpo_hard | agent_sft_hard | 相同 |
| agent_grpo_longchain | agent_sft_longchain | 相同 |
| agent_grpo_multitool | agent_sft_multitool | 相同 |
| agent_grpo_planning | agent_sft_planning | 相同 |
| agent_grpo_multistep | agent_sft_multistep | 相同 |
| agent_grpo_28 | agent_sft_28 | 相同 |
| agent_grpo_balanced | agent_sft_balanced | 相同 |
| agent_grpo_hard_outcome | agent_sft_hard | 相同 |
| agent_grpo_multitool_v1_buggy | agent_sft_multitool | 相同 |
| agent_grpo_long_mixed | agent_sft_long_mixed | 相同 |
| agent_grpo_mixed | agent_sft_mixed | 相同 |

**根因**：TRL 1.9.2 在 `PeftModel.from_pretrained` 加载已有 adapter 续训 GRPO（β≠0）时，
内部新增 ``ref'' adapter 作 KL 参照，训练日志正常（loss/grad_norm 均变化），但保存的
权重与初始 adapter 字节一致——梯度未落到最终保存的 `default` adapter 上。
仅使用 fresh LoRA 的路径（`agent_grpo_hard_cold`、`agent_math_grpo`）真正训练过。

**影响**：论文/README 中 “SFT→GRPO（过程奖励）达到 98.3%/99%/97.5%” 的结论实际只反映了 SFT；
“GRPO 与 SFT 曲线重合”的观察是 bug 的必然结果，而非真实结论。

**修复与补充**：
- [x] 定位并修复：`merge_and_unload()` 合入预热 adapter 后新建 fresh LoRA（见 `remote/step503_ma_grpo.py`）
- [x] 复跑 Hard GRPO（修复版，过程奖励 60 步 β=0.01 / β=0.05 20+60 步 / 仅结果奖励 30 步）并评估
- [ ] 复跑 Multi-step GRPO（修复版）并评估（待跑）
- [ ] 视额度复跑 Long-chain / Multi-tool / Planning GRPO
- [ ] 用哈希校验脚本（`remote/step5xx` 中的 `ADAPTER_HASH` 检查）固化为 CI 式检查

**修复后真实数字（Hard 测试 120 条）**：

| 模型 | 单调用评测器 | 多调用评测器 |
|---|---|---|
| SFT | 98.3% | 66.7% |
| GRPO 过程奖励（β=0.01，60 步） | 3.3% | 2.5% |
| GRPO 过程奖励（β=0.05，20/60 步） | 2.5% / 4.2% | – |
| GRPO 仅结果奖励（β=0.05，30 步） | – | 0.8% |

**结论修正**：真实 GRPO 在 SFT 已饱和的任务上是破坏性的（一次调用+叙述退化模式）；
MultiApp 基准（SFT 未饱和 2.5%）修复后 GRPO 从 2.5% → 12.5%，RL 增益依赖未饱和分布。

### P1-1：MultiApp-Agent 的 web 保留应用 0% 缺“可学习性”验证

**问题**：web 保留应用通过率全为 0%，但缺少对照实验证明“任务本身可学”，
无法排除“任务设计过难/验证器过严”的质疑。

**补充实验**：把 `web` 应用加入训练（SFT，含 web schema），在测试集 web 任务上评估；
若通过率显著上升，则证明基准可学习，0% 是零样本迁移极限而非任务缺陷。

**结果（2026-08-07）**：
- SFT + web 入训练（64 web 样本 + 576 常规）：测试 web 保留应用仍 0%（平均调用 17.6、错误 176），
  SFT 风格模型在交互循环中即使见过 web 也学不会（负结果）；
- GRPO + web 入训练（修复版，45 步，adapter 哈希 69a540e4… ≠ 初始）：测试 web 保留应用仍 0%，
  但工具选择准确率 84.5%、web_research 精确计划率 65%——选得对、按顺序调，参数仍错。
- **共同失败模式**：把 URL 当正文传给 extract_numbers，不读取 get_webpage 的返回；
  即 0.6B 在该流水线里学不会“工具结果→下一步参数”的接地。两条正对照都指向同一瓶颈，
  而非零样本迁移或任务不可学。

**更新结论（P1-1 关闭）**：web 0% 的根因是工具结果接地能力缺失，由分布内正对照确认；
后续方向应围绕“显式要求模型引用工具返回片段”的奖励/数据设计，而非加数据量。

### P1-2：70B QLoRA 评估结果已找回并核验（2026-08-08 备份审计时发现）

**原问题**：曾认为 `qlora/models/qlora_70b_sft/` 只有 adapter + train_info、
无 GSM8K 评估结果，早期 commit 中 “base 95% vs SFT 50%” 找不到 JSON。

**现状（已解决）**：`results/qlora/base_72b_eval.json` 与
`results/qlora/qlora_70b_sft_eval.json` 均存在，且为同一 100 条 GSM8K 子集
（逐题对比，顺序一致）：基座 95/100，QLoRA-SFT 50/100；SFT 后平均回复长度
从 171.6 字符降到 7.5 字符，模型直接报答案不写推理。adapter 权重
（421 MB safetensors）已从 `backup/chap11_core_final_20260806.tar.gz` 恢复至
`qlora/models/qlora_70b_sft/`。REPORT §6 / README 已同步更正。

**遗留**：新环境无 72B 基座缓存未复跑；可进一步核查 SFT 下降是否由
评测模板（纯问答 vs CoT）放大，以及用带 CoT 的 SFT 数据重训一轮。

### P1-3：数学推理（实验一）缺解码级指标

**问题**：GSM8K 只报 greedy 准确率，未做 pass@k / self-consistency、
难度分层（按推理步数/数值规模）、训练/测试重叠度（leak）检查。

**补充实验**：对 Verl 最优 checkpoint 做 pass@k 与难度分层分析（评估期，成本低）。

### P1-4：无 seed 方差/可复现性数据

**问题**：所有关键实验单 seed 运行，0.6B + RL 的随机性较大，结论缺少置信区间。

**补充实验**：对 Verl canonical 重复 2–3 个 seed（每个 ~27 min，视额度）。

### P2-1：四框架对比的公平性说明不完整

**问题**：Megatron canonical 24 步 vs Verl 45 步、TRL 系 LoRA vs Megatron/Verl 全参，
论文已有部分说明但缺少显式的“对齐协议”表格（步数/组大小/学习率逐项对齐情况）。

**补充**：在论文中增加协议对齐表（纯文档补充，无需新实验）。

### P2-2：结果资产分散

**问题**：结果散落在 `results/` 多个 tar.gz 与 JSON、`remote/` 下多个 eval JSON 中，
缺统一 inventory。

**补充**：`results/README.md` 建立结果索引（文件 → 实验 → 结论）。

## 3. 状态跟踪

| 编号 | 问题 | 状态 |
|---|---|---|
| P0-1 | GRPO no-op | 已定位+修复；Hard 复跑完成（破坏性结论）；Multi-step 待跑 |
| P1-1 | MultiApp web 可学习性 | 完成：SFT/GRPO 双正对照均 0%，根因=工具结果接地 |
| P1-2 | 70B 评估缺失 | 已解决：结果 JSON 已找回并核验（base 95% / SFT 50%），adapter 权重已恢复 |
| P1-3 | GSM8K pass@k/分层 | 待跑（评估期） |
| P1-4 | seed 方差 | 视额度 |
| P2-1 | 协议对齐表 | 论文文档补充 |
| P2-2 | 结果 inventory | results/README.md |
