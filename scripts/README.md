# scripts/ — 端到端编排与关键脚本

## 编排

| 脚本 | 说明 |
|---|---|
| `run_all.sh` | 一键流水线：data → original → deepspeed → megatron → verl → eval → aggregate（可单阶段运行） |
| `env.sh` | 统一环境变量（路径、HF 镜像、NCCL、wandb） |
| `gpu_run.sh` | GPU 锁调度（all / any1 / gpu0 / gpu1），保证实验互不干扰 |
| `run_exp.sh` | 实验包装器：GPU 锁 + nvidia-smi 采样 + 训练 + 统一评估 + 结果 JSON |

## 各框架关键脚本

| 框架 | 训练 | 评估/导出 |
|---|---|---|
| original | `step33_quicktest.sh` / `step34_pipeline.sh` / `orig_run.py` | `step35_eval_original.sh` |
| deepspeed | `step47_ds_baseline.sh` / `ds_train_grpo.py` + `ds_*.yaml`；消融 `step75/86_*.sh` | 内置统一评估 |
| megatron | `step90_megatron_canonical.sh` / `meg_run_grpo.sh` + `meg_gsm8k.yaml`；消融 `step160_meg2_full.sh` | `step91_megatron_eval.sh`（Bridge 导出 + 统一评估） |
| verl | `step88_verl_canonical.sh` / `verl_run_fsdp.sh`；消融 `step94_verl_ablations.sh` + 参考组 `step129/134` | `step95_verl_eval.sh`（自动 FSDP 合并） |

## 公共工具

| 脚本 | 说明 |
|---|---|
| `gsm8k_eval.py` | 统一评估（greedy，数值抽取，容差 1e-4） |
| `gpu_stats.py` | nvidia-smi 采样 CSV → 均值/峰值 |
| `aggregate.py` | 汇总所有结果 JSON → summary.json + 表格 |
| `step112_consolidate_fsdp.py` | verl FSDP 分片 → HF pytorch_model.bin |
| `meg_gsm8k_agent_unified.py` | Megatron GSM8KAgent 统一奖励补丁（修复默认奖励稀疏） |

> 注：`step90_megatron_canonical.sh`（默认奖励版本）仅供复现“奖励稀疏”问题；
> 有效结果请使用 `step160_meg2_full.sh`（统一奖励）。其余 step 脚本的完整历史版本见
> `../remote/` 与远程 `/mnt/data/scripts/`。
