# Megatron 默认奖励稀疏性（重要发现）

## 现象

Megatron-LM 官方示例的 GSM8K 奖励（`examples/rl/environments/math/gsm8k_agent.py`）
默认 `answer_format="boxed"`，且 `format_reward / negative_reward / partial_end_reward` 全为 0：

> 只有“以正确的 `\boxed{答案}` **干净收尾**（后面没有其他文字）”才给 1.0，否则 0。

对 Qwen3-0.6B（未按该格式训练）而言，绝大多数响应不满足条件 → 每个 prompt 组内奖励全 0
→ 归一化优势全 0 → **梯度为 0**。

## 证据（本实验实测）

| 运行 | 非零梯度步数 | 说明 |
|---|---|---|
| 原 canonical（24 步） | 9 / 24 | 导出模型 ≈ 基座 + 零星更新 → 45.0% |
| meg_g4 / meg_beta01 / meg_lr5e6（16 步） | **0 / 16** | 三个导出 HF 模型字节相同（=基座）→ 44.0% 就是基座成绩 |
| meg_g16 / meg_beta0（16 步） | 4 / 1 | 近似基座 |
| **修复后** meg2_canonical（24 步） | **24 / 24**（grad norm 0.89–1.48） | 52.6% |
| 修复后冒烟（8 步） | 8 / 8 | 0.86–1.29 |

判断方法：看训练日志每步 `grad norm`（全 0 = 没学）；把导出模型按字节哈希对比
（多个不同实验导出相同 = 权重没变）；不能只看“loss 正常、checkpoint 正常保存”。

## 修复

把 `GSM8KAgent` 的提示词与奖励改成与统一评估（`common/gsm8k_eval.py`）完全一致：

- 提示词：要求以 `Final Answer:` 收尾（与 DeepSpeed/Verl 同一 prompt）；
- 奖励：用相同正则抽取答案（`Final Answer:` / `####` / 最后一行数值），
  数值匹配容差 1e-4，正确=1.0 错误=0.0；
- 补丁文件：`scripts/meg_gsm8k_agent_unified.py`（替换
  `examples/rl/environments/math/gsm8k_agent.py`）。

## 结论

**“训练循环跑通”不等于“模型在学”**。框架示例的默认奖励可能不适配目标基座模型；
跑完必须用梯度统计 + 权重哈希 + 验证集曲线三重校验。这是本工作最有价值的方法论教训之一。
