# MathQwen — Qwen3-0.6B 小参数模型数学推理强化训练（GSM8K GRPO）实验结果汇总

统一评估：GSM8K 测试集，greedy 解码，数值精确匹配（容差 1e-4）。
所有实验使用 Qwen3-0.6B 小参数模型，双卡 RTX 5090（sm_120，无 NVLink），
除注明外均为 500 训练样本、3 epoch、G=8；hello-agents 仅作为起点案例。

## 原始案例（HelloAgents 0.2.5，Qwen3-0.6B）

| 模型 | 准确率(500题) | 备注 |
|---|---|---|
| 基线 | 42.2% | 未训练 |
| quick SFT（10 样本） | 44.0% | 1 epoch |
| quick GRPO（5 样本） | 45.4% | 1 epoch，基座出发 |
| pipeline SFT（100 样本 2ep） | **57.0%** | 单卡 37s |
| pipeline GRPO（100 样本 2ep） | 2.4% | 默认 lr=5e-5 → 策略坍塌 |

关键修复：hello-agents 默认 fp16 与 transformers 5.x 在 sm_120 上的 bf16 autocast 冲突
（GradScaler 崩溃），运行时强制 bf16。

## DeepSpeed（TRL 1.9.2 + Accelerate 1.14 + DeepSpeed 0.19.3，torch 2.9.0+cu128）

基线：500 样本、G=8、lr=1e-6、β=0.001、ZeRO-2、2 卡 → **46.8%**（500题），102 min。

消融（200 样本快速协议，评估 200 题）：

| 实验 | 变量 | 准确率 | 训练墙钟(s) |
|---|---|---|---|
| ds_canonical200 | 对照组（ZeRO-2, G=8） | 42.0% | 695 |
| ds_g4 | G=4 | 40.0% | 334 |
| ds_g16 | G=16 | 42.5% | 1334 |
| ds_beta0 | β=0 | 43.5% | 737 |
| ds_beta01 | β=0.01 | 40.0% | 657 |
| ds_lr5e7 | lr=5e-7 | 44.5% | 699 |
| ds_lr5e6 | lr=5e-6 | 44.0% | 675 |
| ds_rew_len | 长度惩罚奖励 | 41.0% | 683 |
| ds_rew_fmt | 格式奖励 | 41.5% | 661 |
| ds_lora8 | LoRA r=8 | 41.0% | 659 |
| ds_lora32 | LoRA r=32 | 44.0% | 657 |
| ds_ddp | DDP 2卡 | 40.5% | 809 |
| ds_zero3 | ZeRO-3 2卡 | 40.0% | 785 |
| ds_1gpu | 单卡 | 37.0% | 1373 |

要点：2 卡相对 1 卡加速比约 1.98x（接近线性）；DDP 峰值显存 29.9GB 接近 32GB 上限，
ZeRO-2 峰值仅 18.0GB；ZeRO-3 在该规模无显存收益且有通信开销。

## Megatron-LM（NVIDIA 官方 GRPO）

环境：Megatron-LM main + Megatron-Bridge 0.6.0 + torch 2.10.0+cu130 + flash-attn 2.8.3（sm_120）。
Qwen3-0.6B HF→Megatron 权重转换成功（distcp）；冒烟训练成功（2 步 + 评估，rc=0）。
canonical 训练成功（24 步、G=8、全参、双卡、MAX_SEQ=1024，19 min）：**52.6%**（500题）。
注意：早期 MAX_SEQ=2048 时约 16 步后 RoPE 内核忙等；编译 flash-attn 2.8.3 并补丁
DotProductAttention 后，canonical 在 MAX_SEQ=2048 下稳定完成 24 步。

**重要发现（默认奖励稀疏性）**：官方 GSM8KAgent 默认只认“以正确 \boxed{} 干净收尾”的回答，
format/negative/partial_end 奖励全为 0，导致 Qwen3-0.6B 大部分批次奖励全 0、零梯度。
首次 canonical（24 步）仅 9 步有梯度（45.0%，基本等于基座）；消融 meg_g4/beta01/lr5e6
16 步全零梯度，三个导出模型字节相同（=基座）。
修复（提示词改为 Final Answer: 收尾 + 与 gsm8k_eval 相同的数值抽取奖励）后冒烟验证
8/8 步梯度非零，重跑结果：

| 实验（统一奖励） | 变量 | 准确率 | 评估样本数 |
|---|---|---|---|
| meg2_canonical | G=8, β=0.001, lr=1e-6, 24步 | **52.6%** | 500 |
| meg2_g4 | G=4 | 48.0% | 200 |
| meg2_g16 | G=16 | 46.5% | 200 |
| meg2_beta0 | β=0 | 40.0% | 200 |
| meg2_beta01 | β=0.01 | 43.0% | 200 |
| meg2_lr5e6 | lr=5e-6 | 43.5% | 200 |

## Verl（verl 0.9.0.dev0 + vLLM 0.26.0 + torch 2.9.0+cu128）

canonical：FSDP 全参 + vLLM rollout（gpu_memory_utilization=0.45）、G=8、lr=1e-6、β=0.001、
45 步、27 min → **68.8%**（500题），验证集 0.686，平均响应长度 200。
训练期间双卡平均利用率 70.2%，显存均值 15.4GB/卡，峰值 26.9GB/卡。

消融（2 epoch、batch 64、评估 200 题）：verl_n4 / verl_n16 / verl_kl0 / verl_kl01 /
verl_lr5e7 / verl_b128 / verl_gmem03 / verl_gmem09（结果 JSON 见本目录）。

| 实验 | 变量 | 准确率(200) | 训练墙钟(min) | 备注 |
|---|---|---|---|---|
| verl_n4 | G=4 | 46.5% | 12.9 | GPU 利用率 62.8% |
| verl_n16 | G=16 | 54.5% | 39.8 | 每步 57.9 万 token |
| verl_kl0 | β=0 | 51.5% | 22.0 | KL 无约束 |
| verl_kl01 | β=0.01 | 53.0% | 22.0 | KL 过强 |
| verl_lr5e7 | lr=5e-7 | 44.0% | 22.0 | 低 lr 收敛不足 |
| verl_b128 | batch=128 | 43.0% | 19.0 | 仅 8 步 |
| verl_gmem03 | vLLM 0.3 | 51.0% | 21.5 | 步时升至 71s |
| verl_gmem09 | vLLM 0.9 | OOM | 2.4 | vLLM 初始化即 OOM |

关键修复：TransferQueue 依赖需手工安装；flash_attention_2 硬编码改 sdpa；
ppo_max_token_len_per_gpu 24576→8192（vocab=151936 logits OOM）；
FSDP 分片 checkpoint 需按 Shard(dim=0) 合并导出 HF 权重。

## 跨框架最终对比（GSM8K test，greedy）

| 训练栈/配置 | 准确率 | 评估样本数 | 训练墙钟 | GPU 利用率均值 |
|---|---|---|---|---|
| 基线 Qwen3-0.6B | 42.2% | 500 | -- | -- |
| hello-agents 起点案例·SFT | 57.0% | 500 | 37 s | -- |
| hello-agents 起点案例·GRPO（默认） | 2.4% | 500 | 20 min | -- |
| DeepSpeed GRPO（ZeRO-2） | 46.8% | 500 | 102 min | 21.6% |
| Megatron-LM GRPO（统一奖励） | 52.6% | 500 | 19 min | 17.9% |
| **Verl GRPO（FSDP+vLLM）** | **68.8%** | 500 | 27 min | 70.2% |

完整实验脚本、日志与结果 JSON 位于远程 /mnt/data/projects/chap11，本地镜像位于 chap11/。

## 扩展实验一：参数量摸高（QLoRA 挑战 72B）

目标：在双卡 RTX 5090（2×32 GB）上跑通尽可能大参数量的微调训练。
方案：Qwen2.5-72B-Instruct，bitsandbytes NF4 4-bit 量化 + LoRA(r=16) + `device_map="auto"`
双卡分片（无 DeepSpeed），TRL SFTTrainer，GSM8K 300 样本 chat 格式。

| 指标 | 值 |
|---|---|
| 参数量 | 72B（4-bit 基座约 36 GB + LoRA） |
| 双卡显存 | GPU0 16.1 GB / GPU1 27.2 GB（峰值） |
| 训练 | 40 步，5.5 min，global batch 8，lr=2e-4 |
| loss | 2.248 → 0.405（末步 0.082） |
| token 准确率 | 98.5% |
| 基座 GSM8K（100 题） | **95.0%**（平均响应 172 token，正常推理） |
| QLoRA-SFT 后（100 题） | 50.0%（平均响应 7.5 token——SFT 数据只有答案，模型学得过度简洁，实证记录） |

工程修复（sm_120 / TRL 1.9.2）：
- `dtype=`（非 `torch_dtype`）避免加载路径差异；
- TRL 1.9.2 chunked CE 与 device_map 分卡冲突 → `loss_type="nll"`；
- TRL `_patch_chunked_ce_lm_head` 与 bnb 的 partial forward 不兼容 → 补丁兼容 partial（`sft_trainer.py`）。

wandb run：`qlora_70b_sft`（agenticrl 项目）。
