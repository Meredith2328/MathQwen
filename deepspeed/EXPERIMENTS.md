# DeepSpeed Track: TRL GRPOTrainer + Accelerate + DeepSpeed

统一协议（与 `../EXPERIMENTS.md` 一致）：Qwen3-0.6B、GSM8K、GRPO、
LoRA r=16 α=32（q_proj,v_proj）、bf16、lr=1e-6、β(KL)=0.001、
max_completion_length=512、G=8、500 prompts、64 prompts/step、约 3 epoch。

## 脚本

- `train_grpo.py`：可配置训练脚本（--exp/--num-generations/--beta/--lr/--lora-r/--reward/--torch-compile/--grad-checkpoint/--bf16/--fp16/--max-samples/--output-dir/--steps）。
- `ds_zero2.json` / `ds_zero3.json` / `ds_zero3_offload.json`：DeepSpeed 配置。
- `run_exp.sh <exp> <all|any1> -- <train args>`：训练 + GPU 采样 + 评估 + 汇总 JSON。
- `merge_results.py`：合并 train/eval/gpu JSON 为统一 schema。

## 实验矩阵

| 组 | 实验 | 变更 vs canonical | GPU |
|---|---|---|---|
| 冒烟 | `smoke` | 64 prompts、2 steps | 2 |
| 基线 | `baseline_zero2` | 无 | 2 |
| 分布式 | `dist_ddp` | 无 DeepSpeed（accelerate DDP） | 2 |
| 分布式 | `dist_zero3` | ZeRO-3 | 2 |
| 分布式 | `dist_zero3_offload` | ZeRO-3 + CPU offload | 2 |
| 分布式 | `dist_1gpu` | 1 GPU，per-device batch=64（总 batch 同） | 1 |
| 分布式 | `dist_2gpu_lrscale` | 2 GPU，lr*sqrt(2) 缩放 | 2 |
| 算法 | `algo_g4` / `algo_g16` | G=4 / 16 | 2 |
| 算法 | `algo_beta0` / `algo_beta0p01` | β=0.0 / 0.01 | 2 |
| 算法 | `algo_lr5e-7` / `algo_lr5e-6` | lr | 2 |
| 奖励 | `reward_acc_len` | accuracy+长度惩罚 | 2 |
| 奖励 | `reward_acc_format` | accuracy+Final Answer 格式 | 2 |
| 效率 | `eff_fp16` | fp16 | 2 |
| 效率 | `eff_compile` | torch.compile | 2 |
| 效率 | `eff_gradckpt` | gradient checkpointing | 2 |
| 效率 | `eff_lora8` / `eff_lora32` | LoRA r=8 / 32 | 2 |

说明：消融实验统一跑 12 steps（约 1.5 epoch）以保证可比性与时间可控；
baseline 跑满 canonical（约 3 epoch / 24 steps）。若时间紧张按
基线 > 分布式 > 算法 > 奖励 > 效率 的优先级取舍。
