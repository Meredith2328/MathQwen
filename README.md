# MathQwen：0.6B 小模型的数学推理与 Agentic RL 实验

这个仓库记录了一次完整的“小模型强化学习”实验旅程。起点是 Datawhale 第 11 章的
hello-agents 案例，但后来的内容已经远远超出了那个案例：我们在双卡 RTX 5090 上，
以 Qwen3-0.6B 为研究对象，先做数学推理（GSM8K），再做 Agentic 工具调用，最后自建了
一个跨应用的长程工具基准，顺带挑战了一下 72B 的 QLoRA 微调。

如果你想快速了解我们做了什么、结论是什么，读这份 README 就够；想深入理解每一步的
设计和踩过的坑，请看 [REPORT.md](REPORT.md)（教学级实验报告）和
[paper/paper.pdf](paper/paper.pdf)（29 页论文）。所有数字都对应 `results/` 里的
JSON 文件，训练曲线都在 wandb 项目 `10pi-fudan-university-school-of-management/agenticrl`
里，可以逐条对照。

## 我们做了什么

| 实验 | 内容 | 关键结果 |
|---|---|---|
| 一 · 数学推理 | GSM8K GRPO，对比 DeepSpeed / Megatron-LM / Verl 三套训练栈（含 hello-agents 起点） | Verl 68.8%（基座 42.2%） |
| 二 · Agentic 工具链 | Easy→Multi-step→Hard→Long-chain→Multi-tool→Planning 六档任务族 | SFT 后 97–100% |
| 二 · 长链探索 | 训练分布右移、覆盖式平衡、长度提示 | 4–28 步全长度 96.7% |
| 三 · MultiApp-Agent | 自建 9 应用 / 47 工具 / 三层防泄露基准 | GRPO 12.5%，pass@3 16.7% |
| 四 · 72B QLoRA | Qwen2.5-72B 4-bit + LoRA，双卡 64 GB | 40 步 SFT 跑通（评估待补） |

## 最值得说的三个结论

**1. 0.6B 能被 Agentic RL 显著提升，但“跑通”不等于“跑好”。**
Verl 用 27 分钟把 GSM8K 从 42.2% 提到 68.8%；而 hello-agents 默认 lr=5e-5 会把模型
直接练塌（57%→2.4%）。正确超参（lr=1e-6，β=0.001）才稳定。

**2. 我们抓出并修复了一个隐蔽的 TRL bug，顺带修正了论文结论。**
早期报告里“SFT→GRPO 与 SFT 持平（98.3%）”是假的：TRL 1.9 的 “ref adapter” 续训机制
导致保存的 GRPO 权重和 SFT 初始化逐字节相同（md5 全等），GRPO 根本没跑。修复后复跑，
真实 GRPO 在 SFT 已饱和的 Hard 任务上反而崩塌（3.3%），而在 SFT 未饱和的
MultiApp 基准上能把 2.5% 提到 12.5%。审计方法和修正后的数字见
[GAP_ANALYSIS.md](GAP_ANALYSIS.md) 和 [REPORT.md](REPORT.md) §4.3。

**3. 0.6B 的 Agent 能力边界在“工具结果利用”，不在“工具选择”。**
基座模型在从未见过的 web 任务上选对工具的概率有 96.5%，但跨应用长程任务通过率只有
10.8%——失败几乎都发生在“读完工具返回后不会串接进下一步”。web 保留应用通过率始终
为 0%，我们做了两组分布内正对照（把 web 加进训练再 SFT / GRPO），结果仍然是 0%：
模型能选对工具（84.5%）、能按顺序调用（精确计划 65%），却总把 URL 当正文传给
下一个工具。所以这不是“任务太难”或“零样本迁移”，而是 0.6B 在这个流水线里
**学不会“工具结果→下一步参数”的接地**——这是比单纯报一个 0% 更有价值的结论。

## 复现

环境：Ubuntu 22.04，2× RTX 5090（sm_120，无 NVLink），Python 3.10，bf16。
完整环境档案见 [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)。

```bash
# 实验一：四框架端到端
bash scripts/run_all.sh

# 实验二：Agentic 工具链（数据 → SFT → GRPO → 评估）
python remote/step403_gen_multistep.py
bash remote/step406_launch_sft.sh
bash remote/step407_launch_grpo.sh

# 实验三：MultiApp 基准
bash remote/step520_ma_data.sh
bash remote/step522_ma_sft.sh
bash remote/step532_ma_grpo_cont.sh

# 实验四：72B QLoRA
bash remote/step237_launch_qlora.sh
```

远端所有脚本在 `/mnt/data/scripts/step4xx/step5xx`，数据在 `/mnt/data/projects/chap11`，
时间点备份在 `/mnt/data/backups/` 和本仓库 `backup/`。

## 目录结构

```
chap11/
├── README.md            # 本文件
├── REPORT.md            # 教学级实验报告（推荐从这读起）
├── GAP_ANALYSIS.md      # 实验缺口审计与修正记录
├── EXPERIMENTS.md       # 实验一协议
├── EXPERIMENTS_EXP2.md  # 实验二/三协议与修正
├── scripts/ common/     # 四框架编排与统一评估
├── original/ deepspeed/ megatron/ verl/
├── agent_math/ results/ # 实验二数据与全部结果 JSON
├── ma_bench/            # 实验三基准（数据/模型/结果/分析）
├── qlora/               # 实验四
├── remote/              # 远端脚本（含 step482 多调用评测器）
├── paper/               # 论文
├── showcase/ showcase_agentic/   # 可视化展示
├── docs/                # 环境/GPU/奖励设计
└── backup/              # 备份
```

## 说明

- 作者：Meredith2328；论文署名同为 Meredith2328。
- 所有训练统一接 wandb（`agenticrl` 项目），run id 与结果 JSON 一一对应。
- 涉及敏感信息（远端密码、wandb key）的文件已改为环境变量/本地忽略文件，
  提交到 git 的内容不含任何凭据。
