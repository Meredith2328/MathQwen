<p align="center"><strong>MathQwen</strong> — 0.6B 小模型在双卡 RTX 5090 上的数学推理与 Agentic RL 完整实验记录。</p>

<p align="center">
  <a href="REPORT.md">实验报告</a> ·
  <a href="paper/paper.pdf">论文 PDF</a> ·
  <a href="GAP_ANALYSIS.md">审计与修正</a> ·
  <a href="https://meredith2328.github.io/posts/notes/ml/trl-1.9.2-grpo-ref-adapter-silent-noop.html">配套博客</a>
</p>

---

## 实验总览

| 实验 | 内容 | 关键结果 |
|---|---|---|
| 一 · 数学推理 | GSM8K GRPO（DeepSpeed / Megatron-LM / Verl） | Verl **68.8%**（基座 42.2%） |
| 二 · Agentic 工具链 | Easy → Planning 六档任务族与长链探索 | SFT 97–100%，4–28 步全长度 **96.7%** |
| 三 · MultiApp-Agent | 自建 9 应用 / 47 工具防泄露基准 | GRPO **12.5%**（SFT 2.5%），pass@3 16.7% |
| 四 · 72B QLoRA | Qwen2.5-72B 4-bit + LoRA（双卡 64 GB） | 40 步 SFT 跑通 |

## 上游开源贡献

- **hello-agents 学习率修复（已合入）**：默认 `lr=5e-5` 会导致 0.6B 模型崩塌（GSM8K 57.0% → 2.4%），压低至 `1e-6` + `β=0.001` 恢复稳定 —— [datawhalechina/hello-agents#771](https://github.com/datawhalechina/hello-agents/pull/771)。
- **TRL 1.9.2 GRPO 静默空训 Bug**：`PeftModel.from_pretrained` 续训 GRPO 时 `ref` adapter 继承 `inference_mode=True` 导致策略权重零更新 —— [huggingface/trl#6700](https://github.com/huggingface/trl/issues/6700) / [PR #6701](https://github.com/huggingface/trl/pull/6701) / [证据链](docs/TRL_REF_ADAPTER_BUG.md)。

## 复现

环境：Ubuntu 22.04，2× RTX 5090，Python 3.10，bf16（详见 [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)）。

```bash
bash scripts/run_all.sh                    # 实验一：四框架端到端
bash remote/step406_launch_sft.sh          # 实验二：Agentic SFT
bash remote/step407_launch_grpo.sh         # 实验二：Agentic GRPO
bash remote/step532_ma_grpo_cont.sh        # 实验三：MultiApp GRPO
bash remote/step237_launch_qlora.sh        # 实验四：72B QLoRA
```

## 文档

- [**完整实验报告**](./REPORT.md)
- [**实验缺口审计与修正**](./GAP_ANALYSIS.md)
- [**实验协议（一 / 二三）**](./EXPERIMENTS.md) · [**EXPERIMENTS_EXP2.md**](./EXPERIMENTS_EXP2.md)
- [**TRL Ref Adapter Bug 复现档案**](./docs/TRL_REF_ADAPTER_BUG.md)
