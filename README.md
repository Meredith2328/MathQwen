# MathQwen：0.6B 小模型的数学推理与 Agentic RL

> 作者：Meredith2328 · 2026 年 8 月

**0.6B 的小模型，在两张 RTX 5090 上，到底能不能被强化学习训出像样的数学推理和
Agent 能力？这个仓库就是这次尝试的完整记录。**

起点是 Datawhale 第 11 章的 hello-agents 案例，本来只想跑通一个示例，
结果做着做着就收不住了：GSM8K 数学推理、Agentic 工具链、自己搭的跨应用基准、
还有 72B 的 QLoRA 摸高，一共四组实验。

想快速知道我们做了什么，读这份 README 就够；想细看每一步的设计和踩过的坑，
读 [REPORT.md](REPORT.md)；想要更正式一点的论述，看 [paper/paper.pdf](paper/paper.pdf)。
所有数字都能在 `results/` 里找到对应的 JSON，训练曲线都在 wandb 项目
`10pi-fudan-university-school-of-management/agenticrl` 里，可以逐条对账。

## 顺手给开源回馈的两件事

实验做一半，撞上了两个开源库的问题，解决完顺手回馈给了上游：

### 1. hello-agents 默认学习率会把小模型练塌（PR 已合入）

hello-agents 第 11 章示例默认 lr=5e-5，对 0.6B 这种小模型来说，一步就能把好不容易
学到的输出分布冲掉：GSM8K 从 SFT 后的 57.0% 直接掉到 2.4%。把学习率压到 1e-6、
配合 β=0.001 才稳下来。修复已经合入上游：
[datawhalechina/hello-agents#771](https://github.com/datawhalechina/hello-agents/pull/771)。

### 2. 抓到 TRL 1.9.2 一个会“假装训练”的 bug（issue + PR）

用 `PeftModel.from_pretrained` 加载已有 adapter 续训 GRPO（`beta != 0`）时，
TRL 自动创建的 `ref` adapter 会继承 `inference_mode=True`，把策略 adapter 一起冻结，
优化器被建成空的。训练日志里 loss、reward、grad_norm 全都正常在动，保存出来的权重
却和初始权重逐字节相同——我们是靠权重哈希审计才发现整轮训练白跑了。
~~真金白银租的卡，训了半天是废的，这谁绷得住啊。~~

修复思路：显式冻结 `ref` adapter，发现模型没有任何可训练参数就直接报错，
不再静默空转。完整证据链在 [docs/TRL_REF_ADAPTER_BUG.md](docs/TRL_REF_ADAPTER_BUG.md)，
最小复现是一个公开的 [Kaggle notebook](https://www.kaggle.com/code/meredith10pi/trl-1-9-2-ref-adapter-silent-no-op-repro)：

- issue：[huggingface/trl#6700](https://github.com/huggingface/trl/issues/6700)
- PR：[huggingface/trl#6701](https://github.com/huggingface/trl/pull/6701)

坐等审核。来龙去脉我也写了一篇[博客](https://meredith2328.github.io/posts/notes/ml/trl-1.9.2-grpo-ref-adapter-silent-noop.html)。

## 我们做了什么

| 实验 | 内容 | 关键结果 |
|---|---|---|
| 一 · 数学推理 | GSM8K GRPO，对比 DeepSpeed / Megatron-LM / Verl（含 hello-agents 起点） | Verl 68.8%（基座 42.2%） |
| 二 · Agentic 工具链 | Easy→Multi-step→Hard→Long-chain→Multi-tool→Planning 六档任务族 | SFT 后 97–100% |
| 二 · 长链探索 | 训练分布右移、覆盖式平衡、长度提示 | 4–28 步全长度 96.7% |
| 三 · MultiApp-Agent | 自建 9 应用 / 47 工具 / 三层防泄露基准 | GRPO 12.5%，pass@3 16.7% |
| 四 · 72B QLoRA | Qwen2.5-72B 4-bit + LoRA，双卡 64 GB | 40 步 SFT 跑通；100 条 GSM8K：基座 95% → SFT 50% |

## 三个最值得说的结论

**1. 0.6B 能被 Agentic RL 显著提升，但“跑通”不等于“跑好”。**
Verl 只花了 27 分钟就把 GSM8K 从 42.2% 提到 68.8%；而 hello-agents 默认的
lr=5e-5 会把模型直接练塌（57%→2.4%）。小模型不是不能训，是方法要用对。

**2. 我们抓出并修复了一个隐蔽的 TRL bug，顺带修正了自己的论文结论。**
早期报告里“SFT→GRPO 与 SFT 持平（98.3%）”是假的：TRL 1.9 的 ref adapter 续训机制
让保存的 GRPO 权重和 SFT 初始化逐字节相同（md5 全等），GRPO 根本没跑。修复后复跑，
真实 GRPO 在 SFT 已饱和的 Hard 任务上反而崩塌（3.3%），在 SFT 未饱和的
MultiApp 基准上却能把 2.5% 提到 12.5%。审计方法和修正后的数字见
[GAP_ANALYSIS.md](GAP_ANALYSIS.md) 和 [REPORT.md](REPORT.md) §4.3。

**3. 0.6B 的 Agent 能力边界在“工具结果利用”，不在“工具选择”。**
基座模型在从未见过的 web 任务上选对工具的概率有 96.5%，但跨应用长程任务通过率
只有 10.8%——失败几乎都发生在“读完工具返回后不会串接进下一步”。web 保留应用
通过率始终是 0%，我们做了两组分布内正对照（把 web 加进训练再 SFT / GRPO），
结果仍然是 0%：模型能选对工具（84.5%）、能按顺序调用（精确计划 65%），却总把
URL 当正文传给下一个工具。所以这不是“任务太难”或“零样本迁移”，而是 0.6B
在这个流水线里学不会“工具结果→下一步参数”的接地——这比单纯报一个 0% 更有价值。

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

远端所有脚本在 `/mnt/data/scripts/step4xx/step5xx`，数据在
`/mnt/data/projects/chap11`，时间点备份在 `/mnt/data/backups/` 和本仓库 `backup/`。

## 目录结构

```
chap11/
├── README.md                    # 本文件
├── REPORT.md                    # 教学级实验报告（推荐从这读起）
├── GAP_ANALYSIS.md              # 实验缺口审计与修正记录
├── EXPERIMENTS.md               # 实验一协议
├── EXPERIMENTS_EXP2.md          # 实验二/三协议与修正
├── scripts/ common/             # 四框架编排与统一评估
├── original/ deepspeed/ megatron/ verl/
├── agent_math/ results/         # 实验二数据与全部结果 JSON
├── ma_bench/                    # 实验三基准（数据/模型/结果/分析）
├── qlora/                       # 实验四
├── remote/                      # 远端脚本（含 step482 多调用评测器）
├── remote/kaggle_repro_trl_ref_adapter/   # TRL bug 最小复现（公开 notebook 同源）
├── paper/                       # 论文
├── showcase/ showcase_agentic/  # 可视化展示
├── docs/                        # 环境/GPU/奖励设计 + TRL bug 档案与 issue/PR 草稿
└── backup/                      # 备份
```

## 说明

- 作者：Meredith2328；论文署名同为 Meredith2328。
- 所有训练统一接 wandb（`agenticrl` 项目），run id 与结果 JSON 一一对应。
- 涉及敏感信息（远端密码、wandb key）的文件已改为环境变量/本地忽略文件，
  提交到 git 的内容不含任何凭据。
