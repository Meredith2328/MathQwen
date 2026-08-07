# MathQwen — Qwen3-0.6B 小参数模型强化学习实验总览

> 本仓库记录两套自成一体的完整实验（起点为 Datawhale 第 11 章 hello-agents 案例，
> 但实验内容已远超该案例，以下全部为我们的原创工作）：
>
> **实验一 · 数学推理提升**：以 Qwen3-0.6B 为载体，用统一 GSM8K GRPO 协议在
> 双卡 RTX 5090（sm_120、无 NVLink）上完整对比 **DeepSpeed / Megatron-LM / Verl**
> 三套工业级训练栈，含 30+ 组消融与完整工程适配记录。
>
> **实验二 · Agentic RL 能力摸高**：多轮工具调用智能体（SFT 预热 + 过程奖励 GRPO），
> 覆盖 Easy→Multi-step→Hard→Long-chain→Multi-tool→Planning 六档任务族，
> 以及跨应用长程工具基准 **MultiApp-Agent**（9 模拟应用 / 47 工具 / 三层防泄露设计），
> 另含 72B QLoRA 参数量摸高实验。
>
> 所有脚本、结果 JSON、日志与论文随本包发布。

## 0. 实验总览

| 实验 | 内容 | 关键结果 |
|---|---|---|
| 实验一 | GSM8K 数学推理：四训练栈 + 30+ 消融 | Verl 68.8%（基座 42.2%） |
| 实验二 A | Agentic 工具链：六档任务族 + 长链上限 + 长度提示 | 97–100% |
| 实验二 B | MultiApp-Agent 跨应用基准（防泄露） | GRPO 12.5%，pass@3 16.7%，web 保留 0% |
| 实验三 | 72B QLoRA 参数量摸高 | 2×32GB 双卡跑通 Qwen2.5-72B SFT |

## 1. 核心结果（GSM8K test，greedy，500 题）

| 训练栈 / 配置 | 准确率 | 训练墙钟 | GPU 利用率均值 | 备注 |
|---|---|---|---|---|
| 基线 Qwen3-0.6B（未训练） | 42.2% | – | – | – |
| hello-agents 起点案例·SFT | 57.0% | 37 s | – | 单卡 |
| hello-agents 起点案例·GRPO（默认超参） | 2.4% | 20 min | – | 策略坍塌（lr=5e-5） |
| DeepSpeed GRPO（ZeRO-2，LoRA r16） | 46.8% | 102 min | 21.6% | lr=1e-6, β=0.001 |
| Megatron-LM GRPO（全参，统一奖励） | 52.6% | 19 min | 17.9% | 24 步，MAX_SEQ=1024 |
| **Verl GRPO（FSDP 全参 + vLLM）** | **68.8%** | 27 min | 70.2% | 45 步，吞吐 ~1800 tok/s |

**三个最有价值的发现**（详见论文 `paper/paper.pdf`）：
1. **0.6B 小参数模型也能通过 Agentic RL 显著提升**：Verl 训练栈把 Qwen3-0.6B 的
   GSM8K 准确率从 42.2% 提到 68.8%（+26.6pp），且只花了 27 分钟；
2. **跑通 ≠ 跑好**：起点案例默认 lr=5e-5 导致 GRPO 策略坍塌（57.0% → 2.4%）；
   正确超参（lr=1e-6, β=0.001）才稳定收敛。
3. **训练栈示例的奖励可能不适用于你的模型**：Megatron 官方 GSM8KAgent 默认只认
   `\boxed{}` 干净收尾的答案，奖励几乎永远为 0，导致大部分迭代零梯度（canonical 24 步仅
   9 步更新；三个消融 16 步全零、导出模型字节相同=基座）。改为统一数值抽取奖励后
   Megatron 从 45.0%（≈基座）修正为 **52.6%**（真实训练）。
4. **Verl 的工程抽象收益显著**：FSDP 全参 + vLLM 动态批处理把 GPU 利用率提到 70%
   （TRL 系 20–45%），27 分钟拿到四框架最高分 68.8%。

## 1.5 效果可视化（最优 checkpoint：Verl GRPO 68.8%）

![四框架对比](showcase/fig_framework_compare.png)

![Verl 训练曲线](showcase/fig_verl_curve.png)

![典型样例：基座 vs 最优 checkpoint](showcase/fig_case_study.png)

**直观指标（500 道测试题逐题对比）**：基座答错、训练后答对的题数 **147**；
训练后退化的仅 **14**；平均响应长度 304.6 → 199.6 token。在线展示页：
[showcase/index.html](showcase/index.html)（浏览器直接打开即可）。
这些图也已加入论文（`paper/paper.pdf` 第 11 节）。

## 2. 环境

| 项 | 值 |
|---|---|
| 硬件 | 2× RTX 5090（32 GB, sm_120, 无 NVLink），CPU 28 核，内存 170 GB |
| 系统 | Ubuntu 22.04；数据云盘挂载 /mnt/data |
| original | hello-agents 0.2.5 + torch 2.9.0+cu128 |
| deepspeed | TRL 1.9.2 + Accelerate 1.14 + DeepSpeed 0.19.3 + torch 2.9.0+cu128 |
| megatron | Megatron-LM main + Megatron-Bridge 0.6.0 + torch 2.10.0+cu130 + flash-attn 2.8.3 |
| verl | verl 0.9.0.dev0 + vLLM 0.26.0 + torch 2.9.0+cu128 |

所有实验统一 bf16、GSM8K 前 500 训练样本、前 500 测试题评估、G=8、lr=1e-6、β=0.001。

> **环境重建档案**：完整可复现的环境记录（硬件/系统、四个 conda 环境精确依赖、
> 模型与数据路径、sm_120 全部补丁、下载镜像技巧、重建步骤）见
> [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)，精确依赖清单见 `requirements/env_dump/`。

## 3. 端到端流水线

```
数据准备（GSM8K 子集，Qwen3-0.6B）
  ├─ hello-agents（起点）──→ SFT → GRPO → 统一评估
  ├─ deepspeed ──→ GRPO(canonical) → 消融×15 → 统一评估
  ├─ megatron  ──→ HF→Megatron 转换 → GRPO(canonical+消融×5) → Megatron→HF 导出 → 统一评估
  └─ verl      ──→ parquet 准备 → GRPO(canonical) → 消融×8 → FSDP 合并导出 → 统一评估
                              ↓
                     aggregate.py 汇总 → 论文/README
```

一键编排：`scripts/run_all.sh`（依次执行数据准备、四框架训练/消融、评估、汇总）。
每个阶段都可独立运行；训练前自动获取 GPU 锁（`scripts/gpu_run.sh`），互不干扰。

## 4. 目录结构

```
chap11/
├── README.md              # 本文件（结果 + 复现指南）
├── EXPERIMENTS.md         # 统一实验协议
├── scripts/               # 端到端编排与关键可执行脚本（含 run_all.sh）
├── common/                # 统一评估 gsm8k_eval.py / gpu_stats.py / aggregate.py
├── original/              # 起点案例（hello-agents）脚本 + 日志 + 结果
├── deepspeed/             # TRL GRPO 训练脚本 + 配置 + 日志 + 结果
├── megatron/              # Megatron GRPO 脚本 + gsm8k.yaml + 日志 + 结果
├── verl/                  # verl FSDP+vLLM 脚本 + parquet 准备 + 日志 + 结果
├── results/               # 全部结果 JSON（统一格式）+ README 汇总
├── paper/                 # LaTeX 论文（paper.tex / paper.pdf / refs.bib）
├── docs/                  # 补充文档（GPU 优化、奖励稀疏性、分布式策略）
└── backup/                # 时间点快照（远程核心 tar + 本地 zip）
```

## 5. 复现步骤

```bash
# 0) 环境与数据（按各框架 requirements 安装；模型/数据集缓存到 /mnt/data）
# 1) 一键流水线（或在 scripts/ 下按阶段独立运行）
bash scripts/run_all.sh
# 2) 汇总全部结果
python common/aggregate.py
# 3) 结果 JSON 与日志自动写入 results/<track>/ 与 <track>/logs/
```

统一评估入口：
```bash
python common/gsm8k_eval.py --model <hf_dir> [--adapter <peft>] --n 500 --max-new-tokens 512 --out out.json
```

## 6.5 实验二：Agent 能力摸高（多轮工具调用智能体）

> 在 GSM8K 数学推理（实验一）之外，本仓库还包含 **Agentic 工具使用强化**完整实验：
> 以 Qwen3-0.6B 为基座，在双卡 5090 上完成 **SFT 预热 → 带过程奖励的 GRPO**，
> 在“必须调用工具”的多轮任务上把最终正确率从基线的个位数/零摸到 98%+。

**任务基准（合成、训练/测试数字不重叠）**：Easy（1 次调用）→ Multi-step（2–3 步链）
→ Hard（4–5 步链/多积和）→ Multi-tool（汇率/单位换算 + 计算器跨工具两步）。

**核心结果（greedy）**：

| 模型 | Easy | Multi-step | Hard | Long-chain | Multi-tool | Planning |
|---|---|---|---|---|---|---|
| 基座 Qwen3-0.6B | 59.0% | 5.8% | 0.0% | 0.0% | 2.0% | 4.2% |
| SFT 预热 | 100% | 100% | 98.3% | 98.3% | 99.0% | 97.5% |

> **修正（2026-08-07 审计）**：早期表格中的 “SFT→GRPO” 行经 md5 审计为
> TRL 1.9 “ref adapter” 保存 bug 的产物（GRPO 权重与 SFT 逐字节相同 = no-op），
> 已删除。修复后复跑 Hard：过程奖励 GRPO 3.3%（单调用口径）/20%（多调用口径）、
> 仅结果奖励 0.8%——真实 GRPO 在 SFT 已饱和的任务上**显著退化**；
> 而 MultiApp 基准（SFT 未饱和 2.5%）修复后 GRPO 提升到 12.5%。详见
> `GAP_ANALYSIS.md` 与 `EXPERIMENTS_EXP2.md` §8。

**关键工程经验**（详见 `EXPERIMENTS_EXP2.md` 与论文第 12 节）：
1. TRL 工具循环产出的是结构化消息（`tool_calls` 字段），奖励必须解析结构化字段而非纯文本标签；
2. SFT 预热后模型熵极低，GRPO 需要 temperature=1.2/top-p=0.95 才能恢复组内多样性；
3. 批量评估必须左填充（right padding 会把短样本解码起点偏移成乱码）；
4. **TRL 1.9 “ref adapter” 续训陷阱**：从已训练 adapter 续训 GRPO（β≠0）时保存的权重
   可能与初始权重字节级一致（md5 相同）；必须 `merge_and_unload()` 后新建 LoRA，
   并用保存哈希校验（详见 EXPERIMENTS_EXP2.md §7.4 与论文 §13.2）。

**链长上限探索**：稳定链路上限 ≈ 训练分布最长区间（6–8 步训练→稳定 ~10 步；
4–14 步→12 步；8–20 步→20 步 93.3%；16–28 步→26–28 步 80–87%，但短链回退 66.7%）。
所有模型在“训练最大步数 + 2~4”处断崖；GRPO 与 SFT 曲线重合，上限是数据分布属性。
详见 `EXPERIMENTS_EXP2.md` §4.5 与论文图 13（`paper/figures/fig_ceiling.png`）。

完整实验记录见 [EXPERIMENTS_EXP2.md](EXPERIMENTS_EXP2.md)，脚本在 `chap11/remote/step4*.py` 与远程
`/mnt/data/scripts/step4*.py`，结果 JSON 在 `results/agent_math/`。

## 6. 关键工程适配清单（sm_120 / 双卡 5090）

- torch 必须 cu128/cu130 构建；PyPI 默认 cu126 不支持 sm_120；
- torch 2.7.1 的 NCCL 半精度 all-reduce 有内存损坏 bug，升级 2.9.0/2.10.0 解决；
- Megatron 原生 RL 需要 flash-attn 2.8.3（sm_120 源码/预编译适配 + CCCL 头文件补齐）；
- Megatron 无 TE 时需 `--no-rope-fusion --no-persist-layer-norm
  --no-gradient-accumulation-fusion` 等，动态批处理缓冲从 20 GB 调至 4 GB；
- Verl：`flash_attention_2` 硬编码改 `sdpa`；`ppo_max_token_len_per_gpu` 24576→8192；
- Verl FSDP 分片 checkpoint 需按 `Shard(dim=0)` 合并导出 HF 权重（`scripts/consolidate_fsdp.py`）；
- 双卡数据并行加速比实测约 1.98×（接近线性）；DDP 峰值显存 29.9 GB vs ZeRO-2 18.0 GB。

详细权衡见 `docs/` 与论文。

## 7. 消融总览（200 题快速协议，详见 results/README.md）

| 框架 | 消融维度 | 关键结论 |
|---|---|---|
| DeepSpeed | G / KL / lr / reward / LoRA / DDP/ZeRO/单卡（15 组） | G=8 最优；β=0.001 最优；lr 在 [5e-7,5e-6] 不敏感；ZeRO-2 显存最优 |
| Megatron | G / KL / lr（修复奖励后 5 组） | G=8 最优；β=0.001 最优；lr=1e-6 最优 |
| Verl | G / KL / lr / batch / vLLM gmem（8 组 + 2 参考） | G=8 最优；β=0.001 最优；gmem=0.9 直接 OOM；协议（步数）比 batch 更关键 |

## 7.5 扩展实验

### 实验一：参数量摸高（QLoRA 挑战 72B）

目标：在双卡 RTX 5090（2×32 GB，合计 64 GB）上跑通尽可能大参数量的微调训练。
方案：Qwen2.5-72B-Instruct 以 bitsandbytes NF4 4-bit 量化（约 36 GB 基座权重）+ LoRA 适配器，
DeepSpeed ZeRO-3 + CPU offload，2 卡并行。脚本见 `scripts/step208-213_*`；
结果（峰值显存、吞吐、loss 收敛、GSM8K 评估）记录于 `results/qlora/`。

### 实验二：Agent 能力摸高（Qwen 0.6B + Agentic benchmark + RL）

目标：在 Agentic RL benchmark 上，用 RL 技巧（工具调用奖励、格式奖励、GRPO）显著提升
Qwen3-0.6B 的智能体能力。基于 verl 的多轮工具调用框架
（`examples/data_preprocess/gsm8k_tool_agent_loop.py` / `agent_loop_get_started`），
结果记录于 `results/agent/`。

> 状态（2026-08-07）：**已完成**。多轮工具 Agent（TRL 1.9.2 原生工具 GRPO）在
> Easy→Multi-step→Hard→Long-chain→Multi-tool→Planning 六档任务上，
> SFT 预热后即达 97–100%；并完成链长上限（训练分布决定）、覆盖式平衡分布 + 长度提示
> （4–28 步全长度 96.7%）等系统性探索。脚本 `remote/step4*.py`、数据 `agent_math/data/`、
> 结果 `results/agent_math/` 与 `results/eval_*.json`。

### 实验三：跨应用长程工具基准（MultiApp-Agent）

按 Toolathlon 方法学构造的可控基准：9 个模拟应用 / 47 工具 / 120 条测试任务，
验证器直接检查最终沙箱状态；三层防泄露设计（应用级保留 `web`、模板级保留 H3–H6、
数值级保留）。结果：基座 10.8% → GRPO 12.5%（执行错误 221→12），pass@3 16.7%，
`web` 保留应用 0%（诚实负结果，证明 0.6B 无法凭空泛化未训练应用语义）。
详见 `EXPERIMENTS_EXP2.md` §7 与论文 §13；脚本 `remote/step500-533_*`。

## 8. 监控与发布

- wandb：所有训练同步至 `10pi-fudan-university-school-of-management/agenticrl`
  （canonical 与全部消融均有完整曲线）；论文与结果 JSON 以 Artifact 上传至同一项目。
- GitHub：本包以独立仓库发布（见仓库 README 与提交历史）。

## 9. 引用

```bibtex
@misc{helloagents2026chap11,
  title  = {Agentic-RL 数学推理训练系统实验研究：HelloAgents / DeepSpeed / Megatron-LM / Verl
            在双卡 RTX 5090 上的对比与权衡},
  year   = {2026},
  note   = {Datawhale hello-agents 第 11 章实验包}
}
```
