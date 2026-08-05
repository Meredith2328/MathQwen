# RTX 5090（sm_120）GPU 优化清单

完整论述见论文 `paper/paper.pdf` 第 10 节；本文是速查版。

## 1. 软件栈

- **torch 必须 cu128/cu130**：PyPI 默认 cu126 构建不支持 sm_120（RTX 5090 计算能力 12.0）。
- 国内网络：download.pytorch.org 不稳定 → 阿里云 wheel 镜像 + 分块断点续传
  （`remote/download_chunked.py`，32 分块 / 8 并发），下载从数小时压到数分钟。
- Megatron-Bridge 0.6.0 会拉 torch 2.13+cu130；flash-attn 2.8.3 需补齐 CCCL
  `nv/target`、`nv/detail` 头文件。

## 2. NCCL（无 NVLink 双卡）

- torch 2.7.1+cu128 下，bf16/fp16 all-reduce 后 barrier 触发
  `illegal memory access`（fp32 正常）——早期 Blackwell NCCL 半精度内核 bug；
  **升级 torch 2.9.0+cu128（NCCL 2.27+）解决**。
- 保留 `CUDA_DEVICE_MAX_CONNECTIONS=1`、`NCCL_DEBUG=WARN`；评估过
  `NCCL_P2P_DISABLE` 与 `NCCL_PROTO=Simple`。

## 3. 混合精度：bf16 优于 fp16

sm_120 原生 bf16；hello-agents 默认 fp16 与 transformers 5.x 的 bf16 autocast 冲突导致
GradScaler 崩溃。全框架统一 bf16。

## 4. 显存规划（GRPO 瓶颈在 rollout）

| 配置 | 显存均值 | 峰值 |
|---|---|---|
| DeepSpeed ZeRO-2（LoRA） | 16.0 GB | 18.0 GB |
| DeepSpeed DDP | 17.8 GB | **29.9 GB**（接近 32 GB 上限） |
| DeepSpeed ZeRO-3 | 17.9 GB | 19.4 GB |
| Megatron（全参） | 13.4 GB | 16.2 GB |
| Verl（FSDP + vLLM 0.45） | 15.4 GB | 26.9 GB |

- 显存峰值由 rollout 数据缓冲主导，不是权重；
- Megatron 动态批处理缓冲默认 20 GB → 4 GB（0.6B 模型用不上那么大）；
- Verl：`ppo_max_token_len_per_gpu` 24576 → 8192（vocab=151936 的 logits 太大）；
- Verl vLLM `gpu_memory_utilization`：0.3 可用但步时 39→71 s；0.45 是稳妥点；
  **0.9 在引擎初始化即 OOM**（vLLM 占 28.5 GB，FSDP 无余量）。

## 5. 利用率与扩展性

- Verl（vLLM 动态批处理）双卡利用率 **70.2%**，TRL 系 20–45%，Megatron 17.9%；
- 1 GPU → 2 GPU 训练加速比 **1.98×**（接近线性）；per-device batch 不变时全局 batch 翻倍，
  准确率 37.0% → 42.0%（batch 翻倍 + 梯度平均收益）。

## 6. 稳定性坑

- Megatron MAX_SEQ=2048 时约 16 步后 logprob 前向 RoPE 内核忙等（99% CPU）；
  编译 flash-attn 2.8.3 + DotProductAttention packed-sequences 补丁后，
  MAX_SEQ=1024（够覆盖 512 输出）稳定；
- Megatron `exit_interval`/`save_interval` 必须能被
  `G × prompts-per-step / global-batch` 整除（G=4/8/16 → 4/8/16），统一取 16。
