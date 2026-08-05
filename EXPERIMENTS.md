# Chapter 11 Agentic-RL 统一实验协议（四框架）

## 0. 目标

以 Datawhale hello-agents 第 11 章（Agentic-RL，GRPO 数学推理）为快速上手起点，
围绕 Qwen3-0.6B 小参数模型，在远程双卡 RTX 5090 上分别用四套训练栈完成同一 GSM8K GRPO 实验：

1. **original（起点案例）**：hello-agents 0.2.5 `RLTrainingTool`（TRL 后端，第 11 章原始案例）
2. **deepspeed**：TRL `GRPOTrainer` + Accelerate + DeepSpeed ZeRO-2/3（超参完全可控）
3. **megatron**：NVIDIA Megatron-LM 官方 GRPO（`train_rl.py` + Megatron-Bridge 权重转换）
4. **verl**：verl `main_ppo`（FSDP 训练 + vLLM rollout）

## 1. 统一配置（canonical）

| 项 | 值 |
|---|---|
| 基座模型 | Qwen/Qwen3-0.6B（本地缓存 /mnt/data/models/Qwen3-0.6B） |
| 数据集 | GSM8K（train 7473 / test 1319）；训练用前 500 条，评估用前 500 条测试题 |
| 算法 | GRPO，group size G=8 |
| 学习率 | 1e-6（RL 阶段） |
| KL | β=0.001（trl beta / verl kl_loss_coef / megatron grpo-kl-beta 对应） |
| 最大输出长度 | 512 tokens |
| 精度 | bf16（5090 原生） |
| LoRA | r=16, α=32, target q_proj,v_proj（TRL 系）；Megatron/Verl 为全参微调（作为框架差异记录） |
| 奖励 | 数值精确匹配（容差 1e-4）：正确=1.0，错误=0.0 |

## 2. 统一评估

统一使用 `common/gsm8k_eval.py`（greedy 解码，n=500）：

```bash
python /mnt/data/projects/chap11/common/gsm8k_eval.py \
  --model <hf_model_dir_or_name> [--adapter <peft_adapter_dir>] \
  --n 500 --max-new-tokens 512 --out <json_path>
```

输出 JSON：`{"accuracy": float, "avg_reward": float, "avg_response_length": float, "num_samples": int, "per_sample": [...]}`

## 3. 结果 JSON 汇总格式

写入 `/mnt/data/projects/chap11/results/<track>/<exp>.json`：

```json
{
  "track": "original|deepspeed|megatron|verl",
  "experiment": "<exp_name>",
  "status": "success|failed",
  "config": {...},
  "metrics": {
    "eval_accuracy": 0.0,
    "eval_avg_reward": 0.0,
    "eval_avg_response_length": 0.0,
    "eval_num_samples": 0
  },
  "gpu": {"gpu0_util_avg": 0.0, "gpu0_mem_avg_mb": 0.0, "gpu0_mem_peak_mb": 0.0},
  "wall_time_s": 0,
  "log": "...",
  "eval_json": "{...}"
}
```

GPU 指标由 `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 5` 后台采样，
训练结束后用 `common/gpu_stats.py` 汇总均值/峰值。

## 4. GPU 调度（远程 2×RTX 5090）

```bash
bash /mnt/data/scripts/gpu_run.sh all   "训练命令"   # 等两张卡都空闲后跑（双卡任务）
bash /mnt/data/scripts/gpu_run.sh any1  "训练命令"   # 等任意一张卡空闲后跑（单卡任务）
```

锁文件：/mnt/data/locks/{gpu0,gpu1,gpu_all}.lock（flock）。训练期间不要手动占用 GPU。

## 5. 各框架实验清单

### 5.1 original（跑通 + 基本对比）
1. quick test：SFT(10样本,1epoch) → GRPO(5样本,1epoch) → 评估
2. 完整流水线：100 样本 SFT 2epoch + GRPO 2epoch + 评估
3. 关键修复：hello-agents 默认 fp16 与 transformers 5.x 在 sm_120 上的 bf16 autocast 冲突（GradScaler 崩溃），强制 bf16

### 5.2 deepspeed（完整消融）
1. 基线：TRL GRPOTrainer + accelerate + DeepSpeed ZeRO-2（2 GPU），canonical 配置
2. 分布式消融：DDP vs ZeRO-2 vs ZeRO-3，1 GPU vs 2 GPU
3. 算法消融：G ∈ {4,8,16}；β ∈ {0.0,0.001,0.01}；lr ∈ {5e-7,1e-6,5e-6}
4. 奖励消融：accuracy / accuracy+长度惩罚 / accuracy+格式奖励
5. 容量消融：LoRA r ∈ {8,16,32}

### 5.3 megatron（官方 GRPO，2 GPU）
1. Megatron-Bridge 转换 Qwen3-0.6B → Megatron 权重（distcp，TP=1，DP=2）
2. 环境：examples/rl/environments/math/gsm8k_agent.py（已补丁为统一奖励）+ 自建 gsm8k.yaml
3. 基线：canonical（grpo-group-size=8, prompts-per-step=64, kl-beta=0.001, lr=1e-6, bf16, MAX_SEQ=1024）
4. 消融：G ∈ {4,8,16}；β ∈ {0,0.001,0.01}；lr=5e-6（EXIT_INTERVAL=16 协议）
5. 评估：Megatron checkpoint → Bridge 转回 HF → 统一 gsm8k_eval.py
6. 重要：默认 \boxed 奖励稀疏导致零梯度（详见 README/论文），必须使用统一数值抽取奖励

### 5.4 verl（完整消融）
1. 数据：examples/data_preprocess/gsm8k.py 生成 train/test parquet（500 子集）
2. 基线：main_ppo + FSDP + vLLM rollout（canonical：train_batch_size=32, n=8, lr=1e-6, kl=0.001）
3. 消融：n ∈ {4,8,16}；β ∈ {0,0.001,0.01}；lr=5e-7；train_batch_size=128；vLLM gpu_memory_utilization ∈ {0.3,0.45,0.9}
4. 关键修复：TransferQueue 依赖手工安装；flash_attention_2 硬编码改 sdpa；
   ppo_max_token_len_per_gpu 24576→8192（vocab=151936 logits OOM）；
   FSDP 分片 checkpoint 按 Shard(dim=0) 合并导出 HF 权重

## 6. 结果摘要（GSM8K test，greedy）

| 训练栈/配置 | 准确率 | 评估样本 | 训练墙钟 |
|---|---|---|---|
| 基线 Qwen3-0.6B | 42.2% | 500 | – |
| hello-agents 起点案例·SFT | 57.0% | 500 | 37 s |
| hello-agents 起点案例·GRPO（默认超参） | 2.4% | 500 | 20 min |
| DeepSpeed GRPO（ZeRO-2） | 46.8% | 500 | 102 min |
| Megatron-LM GRPO（统一奖励） | 52.6% | 500 | 19 min |
| **Verl GRPO（FSDP+vLLM）** | **68.8%** | 500 | 27 min |
