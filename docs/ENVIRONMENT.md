# 运行环境档案（可复现：双卡 RTX 5090）

> 本文件记录 2026-08 实验所用机器的完整环境，用于在新开（或重建）的双卡 RTX 5090
> 实例上复现。精确依赖清单见 `requirements/env_dump/`（pip freeze 全量）与
> `requirements/env_*.txt`；重建脚本线索见 `remote/step*.sh`（编号即安装顺序）。

## 1. 硬件与系统

| 项 | 值 |
|---|---|
| GPU | 2× NVIDIA GeForce RTX 5090（32 GB/卡，sm_120，无 NVLink，PCIe 互联） |
| 驱动 | 595.58.03（CUDA 13.2 兼容 cu128/cu130 运行时） |
| CPU / 内存 | 28 核 / 235 GB RAM |
| OS | Ubuntu 22.04.5 LTS，内核 5.15.0-140-generic，glibc 2.35 |
| 磁盘 | `/` 系统盘 485 GB；`/mnt/data` 数据盘 492 GB（实验后期 96–98% 满） |
| 默认 python | 3.10.12（系统）；各实验用独立 conda 环境（Python 3.10/3.12） |

## 2. 目录布局（约定）

```
/mnt/data/
├── models/Qwen3-0.6B          # 章节实验基座（HF 格式）
├── datasets/gsm8k             # 本地 GSM8K（train/test，HF dataset 格式）
├── hf_cache/                  # HF 缓存（章节实验用，1.5 GB）
├── envs/{ha,ds,megatron,verl} # 四个独立 conda 环境（python -m pip 安装）
├── projects/chap11/           # 本项目（脚本/日志/结果/qlora/agent）
├── scripts/                   # 实验脚本（remote/ 的远程镜像，257 个）
├── locks/{gpu0,gpu1,gpu_all}.lock  # GPU flock 锁
└── backup/                    # 快照与 Megatron 源码备份
/home/ubuntu/hf_cache/         # 72B bnb-4bit 模型缓存（39 GB，放系统盘避免占满数据盘）
```

## 3. 四个实验环境

| 环境 | Python | torch | 关键包 | 用途 |
|---|---|---|---|---|
| `ha` | 3.10.20 | 2.9.0+cu128 | transformers 5.14.1, trl 1.9.2, peft 0.20.0, accelerate 1.14.0, bitsandbytes 0.50.0, datasets 5.0.1 | hello-agents 原始案例 |
| `ds` | 3.10.20 | 2.9.0+cu128 | 同 ha + deepspeed 0.19.3 | TRL GRPO/QLoRA 主环境 |
| `megatron` | 3.12 | 2.10.0+cu130 | Megatron-LM main（源码）、Megatron-Bridge 0.6.0、flash-attn 2.8.3、transformers 5.12.1 | Megatron 原生 GRPO |
| `verl` | 3.12 | 2.11.0+cu130 | verl 0.9.0.dev0（源码 editable）、vllm 0.26.0、transformers 5.10.4 | FSDP + vLLM GRPO |

精确依赖：`requirements/env_dump/env_{ha,ds,megatron,verl}.txt`（pip freeze 全量，
来自 2026-08-06 实测）。注意 `ds` 与 `ha` 包内容几乎一致（ds 额外含 deepspeed）。

## 4. 模型与数据

| 资源 | 路径 | 大小 | 说明 |
|---|---|---|---|
| Qwen3-0.6B | `/mnt/data/models/Qwen3-0.6B` | ~1.2 GB | 章节实验基座（hf-mirror 下载） |
| GSM8K | `/mnt/data/datasets/gsm8k` | ~15 MB | `datasets.load_from_disk` 可用 |
| Qwen2.5-72B-Instruct bnb-4bit | `/home/ubuntu/hf_cache/hub/models--unsloth--Qwen2.5-72B-Instruct-bnb-4bit` | 39 GB | unsloth NF4 预量化，9 分片 |
| 72B LoRA adapter | `qlora/models/qlora_70b_sft/`（仓库内） | ~80 MB | 训练产物（r=16） |
| agent 数据 | `agent/data/{train,test}.jsonl` | <1 MB | 函数调用基准（12 工具，400/150） |

下载注意（重要）：
- huggingface.co 直连被墙，必须走 `HF_ENDPOINT=https://hf-mirror.com`；
- hf-mirror 单连接约 0.7–2 MB/s，Xet 高速模式会 401/断连；最终稳定方案是
  `snapshot_download(max_workers=3, HF_HUB_DISABLE_XET=1)` 续传（~2–3 MB/s）；
- ModelScope（`modelscope download`）也慢（0.4 MB/s），PyPI 用清华源提速
  （`-i https://pypi.tuna.tsinghua.edu.cn/simple`）；
- 首次下载 72B 耗时约 5.5 小时，务必用 `setsid nohup` 保活。

## 5. sm_120 关键适配（重建必读）

1. **torch 版本**：PyPI 默认 cu126 不支持 sm_120；必须 cu128/cu130。
   torch 2.7.1+cu128 的 NCCL 半精度 all-reduce 有内存损坏（illegal memory access），
   **升级 torch ≥2.9.0+cu128 解决**。
2. **混合精度**：全框架统一 bf16；hello-agents 默认 fp16 与 transformers 5.x 的
   bf16 autocast 冲突（GradScaler 崩溃），运行时强制 bf16。
3. **Megatron-LM**：
   - megatron-core 用源码 editable 安装（PyPI 版 API 不匹配）；NVRx 版本断言放宽；
     TransformerEngine 导入可选化（本地 local spec）；
   - 无 TE 时加 `--no-rope-fusion --no-persist-layer-norm
     --no-gradient-accumulation-fusion` 等；
   - 动态批处理推理需要 flash-attn 2.8.3（cp312/cu13 预编译轮子 + 补齐 CCCL
     `nv/target`、`nv/detail` 头文件）；`DotProductAttention` 打补丁支持 packed sequences；
   - 推理缓冲从 20 GB 调至 4 GB；`exit_interval/save_interval` 需能被
     `G×prompts/global_batch` 整除（统一取 16）；
   - 默认 GSM8KAgent 的 `\boxed` 奖励几乎恒 0 → 必须用统一数值抽取奖励
     （`remote/gsm8k_agent_unified.py` 替换 `examples/rl/environments/math/gsm8k_agent.py`）。
4. **verl**：
   - TransferQueue 等依赖需手工安装（`pip install -e .` 不会自动装全）；
   - 多处硬编码 `attn_implementation="flash_attention_2"` 改 `sdpa`
     （`verl/utils/model.py`、`verl/workers/config/model.py` 等）；
   - `ppo_max_token_len_per_gpu` 24576→8192（vocab=151936 logits OOM）；
   - FSDP 分片 checkpoint 需按 `Shard(dim=0)` 拼接两 rank 导出 HF
     （`remote/step112_consolidate_fsdp.py`）。
5. **TRL 1.9.2（ds 环境）**：
   - SFT 大模型用 `SFTConfig`（`max_length`/`dataset_text_field`/`processing_class`）；
   - QLoRA 加载用 `dtype=`（非 `torch_dtype`），`device_map="auto"` 双卡分片；
   - chunked CE 与 device_map 冲突 → `loss_type="nll"`；
   - `_patch_chunked_ce_lm_head` 与 bnb partial forward 不兼容 → 打了兼容补丁
     （`sft_trainer.py`：`getattr(original_forward, '__func__', original_forward)`）。
6. **bitsandbytes 0.50.0**：已验证 sm_120 上 NF4 4-bit 加载/训练正常。

## 6. GPU 调度与实验包装

```bash
bash /mnt/data/scripts/gpu_run.sh all   "命令"   # 双卡（CUDA_VISIBLE_DEVICES=0,1），flock 串行
bash /mnt/data/scripts/gpu_run.sh any1  "命令"   # 单卡
bash /mnt/data/scripts/run_exp.sh <track> <exp> all "命令" [eval_model] [eval_adapter] [notes]
#  → GPU 锁 + nvidia-smi 采样 + 训练 + 统一评估 + results/<track>/<exp>.json
```

长任务一律 `setsid bash -c 'nohup ... & echo $! > /tmp/xxx_pid'` 保活，避免 SSH 断连被杀。

## 7. wandb

```bash
export WANDB_API_KEY=wandb_v1_...
export WANDB_ENTITY=10pi-fudan-university-school-of-management
export WANDB_PROJECT=agenticrl
```

全部实验 run（章节 34 个 + `qlora_70b_sft` + `agent_grpo_smoke`）与
`chap11-experiment-bundle` Artifact 均在该项目。

## 8. 重建步骤（摘要）

1. 系统：Ubuntu 22.04 + NVIDIA 驱动 ≥595；`apt install` 基础工具（aria2、git 等）。
2. 数据盘格式化挂载 `/mnt/data`（500 GB），项目与模型缓存按第 2 节布局。
3. 建四个 conda 环境，逐个按 `requirements/env_dump/env_*.txt` 安装
   （或直接 `pip install -r requirements/env_dump/env_*.txt`）；
   torch 用阿里云 cu128/cu130 wheel 镜像；PyPI 用清华源。
4. 下载模型/数据（第 4 节；注意 mirror 与保活）。
5. 应用第 5 节所有补丁。
6. 冒烟：`remote/step201_bnb_smoke.py`（bnb 4-bit）、`step33_quicktest.sh`（original）、
   `step40_ds_smoke.sh`（DS）、`step68_megatron_smoke.sh`（Megatron）、
   `step88_verl_canonical.sh`（verl）。
7. 全量实验：`scripts/run_all.sh`；72B QLoRA：`remote/step213_qlora_launch.sh`；
   Agent GRPO：`remote/step245_launch_agent_smoke.sh`（数据由 `step240_agent_prep.py` 生成）。

## 9. 注意事项（踩坑记录）

- `/mnt/data` 易满：70B 模型等大文件放系统盘 `/home/ubuntu/`；
- 多任务必须 GPU 锁串行，避免显存互相干扰（DDP 峰值曾到 29.9 GB/卡）；
- 日志/结果实时写盘，重要节点立刻同步本地 + wandb + git；
- 环境被释放前，先下载 `requirements/env_dump/`、`results/`、adapter 权重与备份 tar。
