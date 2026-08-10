# TRL 1.9.2 “ref adapter” 静默 no-op —— 完整审查档案

> 状态：已通过自查 + Kaggle 复现 + pi 独立交叉审查（确认）· 版本：v1.1 · 2026-08-10
> 关联仓库：huggingface/trl · 版本：trl==1.9.2（PyPI 当前最新），peft==0.20.0，transformers==5.14.1
> 关联 issue：[#3031](https://github.com/huggingface/trl/issues/3031)（触发条件相同、症状不同，被关闭为 not-a-bug）

## 0. 结论先行

我们判定：**TRL 1.9.2 在“从已有 PEFT adapter 续训 GRPO”这一官方支持的使用方式下，存在一个静默 no-op bug**：

- 触发条件：`PeftModel.from_pretrained(base, adapter)`（默认 `is_trainable=False`，PEFT 会把该 adapter 的 `inference_mode` 置为 `True`）后直接交给 `GRPOTrainer(..., beta != 0)`。
- 现象：训练循环完整跑完，loss / reward / grad_norm **全部非零且随步变化**，但优化器在创建时是**空的（0 个参数）**，`optimizer.step()` 从未更新任何权重；保存的 adapter 与初始权重**逐字节相同（md5 一致）**。
- 根因：TRL 为续训场景自动创建 “ref” adapter（`grpo_trainer.py` 的 `elif is_peft_model(model) and args.beta != 0.0:` 分支），但传入的配置是 `model.peft_config["default"]`（其 `inference_mode=True`）；PEFT `add_adapter → inject_adapter` 的收尾逻辑按该配置的 `inference_mode` 执行 `set_adapter(active, inference_mode=True)`，**把策略 adapter（default）也一起冻结了**。于是优化器创建时没有任何可训练参数。
- 为什么“看起来活着”：训练循环里 `use_adapter(model, "ref")` 的 `set_adapter` 调用会临时把 default/ref 的 `requires_grad` 翻成 `True`，梯度照常累积、`grad_norm` 非零；loss/reward 随每步采样的不同 prompt 自然变化。但 `optimizer.step()` 无事可做。
- 影响：这是比 #3031 更隐蔽的失败模式。#3031（2025-03）症状是“奖励完全不涨”，被维护者判定为 `is_trainable=False` 导致的零可训练参数；而 TRL 1.9.2 引入自动 ref adapter 后，**训练指标全在动**，只有哈希权重或评估才能发现没训。

## 1. 真实实验的现象（2026-08-05/06，双卡 RTX 5090，Qwen3-0.6B）

### 1.1 md5 审计（本地重新验证）

对 `agent_math/models/` 全部 adapter 的 `adapter_model.safetensors` 计算 md5：

| GRPO 产物 | SFT 初始化 | 是否逐字节相同 |
|---|---|---|
| agent_grpo_hard | agent_sft_hard | ✅ 相同（3adb3b2a…） |
| agent_grpo_longchain | agent_sft_longchain | ✅ 相同 |
| agent_grpo_multitool | agent_sft_multitool | ✅ 相同 |
| agent_grpo_planning | agent_sft_planning | ✅ 相同 |
| agent_grpo_multistep | agent_sft_multistep | ✅ 相同 |
| agent_grpo_28 | agent_sft_28 | ✅ 相同 |
| agent_grpo_balanced | agent_sft_balanced | ✅ 相同 |
| agent_grpo_hard_outcome | agent_sft_hard | ✅ 相同 |
| agent_grpo_multitool_v1_buggy | agent_sft_multitool | ✅ 相同 |
| agent_grpo_long_mixed | agent_sft_long_mixed | ✅ 相同 |
| agent_grpo_mixed | agent_sft_mixed | ✅ 相同 |

对照组（修复后，同样 100/60/30 步）：

| 模型 | 与 SFT 初始化是否不同 |
|---|---|
| agent_grpo_hard_fixed / _b05_20 / _b05_60 / _fixed_outcome / _cold | ✅ 全部不同 |

### 1.2 训练日志（wandb run `agent_grpo_hard`，run id `nltj2aoz`）

该 run 完整跑满 100 步（`AGENT_GRPO_MULTISTEP_OK`），日志中：

```text
{'loss': '-0.2653', 'grad_norm': '0.6469', ...}
{'loss': '0.0908',  'grad_norm': '0.0747', ...}
{'loss': '-0.08117','grad_norm': '1.053', ...}
{'loss': '-0.2468', 'grad_norm': '1.536', ...}
{'loss': '0.2188',  'grad_norm': '1.854', ...}
```

- reward 均值 0.78–1.0、std 0.15–0.40（有真实方差）；
- entropy ~0.02–0.06，`tools/call_frequency` ~3.1–5.0；
- 但保存的 `agent_grpo_hard` 与 `agent_sft_hard` md5 完全一致。

### 1.3 wandb 运行时配置（run `nltj2aoz`）

```yaml
peft_config:
  default:
    inference_mode: true        # ← is_trainable=False 加载的副作用
    peft_version: 0.20.0
  ref:
    inference_mode: true        # ← TRL 用同一个 config 创建的 ref adapter
```

requirements：`trl==1.9.2`、`peft==0.20.0`、`transformers==5.14.1`、`torch==2.9.0+cu128`、`accelerate==1.14.0`。

### 1.4 当时的脚本（git `223b7dd~1` 版本）

```python
model = AutoModelForCausalLM.from_pretrained(args.model, ...)
if args.init_adapter and args.init_adapter != "__none__":
    model = PeftModel.from_pretrained(model, args.init_adapter)  # is_trainable 默认 False
    model.enable_adapter_layers()
else:
    peft_config = LoraConfig(...)
trainer = GRPOTrainer(model=model, ..., peft_config=peft_config, beta=0.01, ...)
trainer.train()
trainer.save_model(args.out)
```

注意：脚本甚至显式调用了 `model.enable_adapter_layers()`，但 TRL 创建 ref adapter 时仍然把 default 重新冻结了（见 §3）。

## 2. Kaggle 最小复现（独立环境，trl 1.9.2 + peft 0.20.0 + transformers 5.14.1）

完整 4-case 差分脚本见 `remote/kaggle_repro_trl_ref_adapter/main_full.py`（CPU、tiny random Qwen2、G=8、4 步、变方差奖励）；对外公开的最小复现见 `remote/kaggle_repro_trl_ref_adapter/main.py`（2 case：buggy + is_trainable 对照，tiny-gpt2）。

| case | 初始化方式 | trainer init 后可训练参数 | 优化器参数数 | 训练中 loss/grad_norm | default 是否变化 | 保存 == 初始 |
|---|---|---|---|---|---|---|
| buggy_real | `from_pretrained` + `enable_adapter_layers()`（照抄真实脚本） | **0** | **0** | **非零且变化**（loss -0.54/0.54，grad_norm 0.020–0.046，reward_std 0.23） | ❌ 否 | ✅ **相同** |
| buggy_plain | 仅 `from_pretrained` | 0 | 0 | 同上 | ❌ 否 | ✅ 相同 |
| trainable | `from_pretrained(is_trainable=True)`（#3031 修法） | 16 | 16 | 非零 | ✅ 是 | ❌ 不同 |
| merge | `merge_and_unload()` + 新 LoRA（本项目修法） | 16 | 16 | 非零 | ✅ 是 | ❌ 不同 |

复现输出摘要（buggy_real）：

```text
trainable params right after trainer init: 0
config[default].inference_mode = True
config[ref].inference_mode = True
log: {'loss': -0.5398, 'grad_norm': 0.0458, 'reward': 0.125, ...}
optimizer param count (captured at creation): 0
default adapter params changed during training: False
saved == init: True
```

## 3. 根因链（源码级）

### 3.1 PEFT 侧

1. `PeftModel.from_pretrained(..., is_trainable=False)`：`load_adapter`（`peft_model.py:1476`）以及 `from_pretrained`（`peft_model.py:514/576`）都会执行 `peft_config.inference_mode = not is_trainable` → **default 的 `inference_mode=True`**。
2. `PeftModel.add_adapter(name, config)` → `BaseTuner.inject_adapter`，收尾（`peft/tuners/tuners_utils.py`，v0.20.0）：
   ```python
   self.set_adapter(self.active_adapters, inference_mode=peft_config.inference_mode)
   self._mark_only_adapters_as_trainable(model)
   if self.peft_config[adapter_name].inference_mode:
       for n, p in model.named_parameters():
           if adapter_name in n:
               p.requires_grad = False
   ```
   其中 `set_adapter(active, inference_mode=True)` 会把 **default 也冻结**（`BaseTuner.set_adapter` 中 `should_require_grad = (key in adapter_names) and (not inference_mode)`）。

### 3.2 TRL 侧（v1.9.2 `trl/trainer/grpo_trainer.py`）

```python
elif is_peft_model(model) and args.beta != 0.0:
    default_config = model.peft_config["default"]
    ...
    model.add_adapter("ref", default_config)   # ← 传入的 config 的 inference_mode=True
    for name, param in model.named_parameters():
        if ".default." in name:
            ref_param = model.get_parameter(name.replace(".default.", ".ref."))
            ref_param.data.copy_(param.data)
```

结果：`add_adapter` 的收尾逻辑按 `inference_mode=True` 把 default 冻结；ref 也因同一配置被冻结。`GRPOTrainer.__init__` 后没有任何可训练参数。

### 3.3 训练循环为什么“看起来正常”

`trl/trainer/utils.py::use_adapter`：

```python
previous_adapter = model.active_adapter
model.set_adapter(adapter_name)          # ← ref 变可训练
try:
    yield
finally:
    model.set_adapter(previous_adapter)  # ← default 变可训练
```

每步 ref logps 计算前后各调用一次 `set_adapter`：`set_adapter("ref")` 时 ref 可训练、default 冻结；退出后 `set_adapter("default")` 时反之。梯度是在 default 处于 active（可训练）的那一段反向传播中累积的 → transformers 的 `clip_grad_norm_` 报出非零 `grad_norm`。但优化器是训练前创建的（当时可训练参数为 0），`optimizer.step()` 空转。注意两者是**交替**可训练，不是同时。

## 4. 替代解释逐条排除

| 替代解释 | 排除依据 |
|---|---|
| 是我们的 `enable_adapter_layers()` 用法错误 | Kaggle buggy_real 与 buggy_plain 都复现；且 wandb config 显示 `inference_mode=True`，TRL 的 add_adapter 收尾会重新冻结 default，与是否调用 `enable_adapter_layers()` 无关 |
| 是 `is_trainable=False` 用户误用（#3031 口径） | #3031 的症状是“奖励不涨、grad_norm≈0、loss 恒定”；我们实测 loss/grad_norm/reward 全部非零变化。is_trainable=False 只是触发条件之一，bug 的核心是 TRL 在 β≠0 续训路径上没有校验/保持策略 adapter 的可训练性 |
| 是我们的 TRL 工具循环补丁引入的 | Kaggle 复现用的是**未打补丁的官方 trl 1.9.2**（pip 直装），复现成功 |
| 是 accelerate/DDP 多卡问题 | Kaggle 复现是单进程 CPU，同样复现；机制与分布式无关 |
| 是保存逻辑问题（save 了错误 adapter） | 保存路径正确（checkpoint 根目录的 default adapter）；default 参数全程 `requires_grad` 冻结、从未更新，保存内容当然等于初始 |
| 是 torch 2.9.0+cu128 问题 | Kaggle 用 torch 2.10.0+cpu 同样复现；机制与 torch 版本无关 |
| 是 reward 函数导致零梯度 | Kaggle 用了保证组内方差的奖励，loss/grad_norm 非零，仍无更新 |
| 是“我们没跑够步数/没到保存点” | 真实 run 完整 100 步并正常保存；Kaggle 复现 4 步即复现 |

## 5. 建议的框架侧修复（供 issue/PR）

1. **初始化校验**：若策略 adapter 可训练参数为 0，`GRPOTrainer.__init__` 直接报错（提示 `is_trainable=True` 或传 `peft_config`），而不是静默空优化器；
2. **ref adapter 创建时不要继承/重放 `inference_mode`**：创建后显式 `set_requires_grad("ref", False)`，并**保持 default 原可训练状态**（PEFT `add_adapter` 的收尾不应把 active adapter 一并冻结）；
3. **防御性日志**：init 时打印可训练参数数量；save 时若权重与初始一致给出警告（本项目已用 `ADAPTER_HASH_INIT/OUT` 实现等价防御）。

## 6. 我们的工程防御（已在生产环境落地）

- 训练脚本在保存后打印 `ADAPTER_HASH_INIT / ADAPTER_HASH_OUT`，两者一致直接报警；
- 修复方式：`warm = PeftModel.from_pretrained(base, sft); model = warm.merge_and_unload()`，再以 `peft_config=LoraConfig(...)` 新建 LoRA（参考策略 = 合并后的 SFT 权重，语义正确）。

## 7. 复现命令

Kaggle notebook 已公开：https://www.kaggle.com/code/meredith10pi/trl-1-9-2-ref-adapter-silent-no-op-repro（CPU 可跑，~2 分钟）。本地等价脚本：`remote/kaggle_repro_trl_ref_adapter/main.py`（最小版，公开 notebook 同源）与 `main_full.py`（4-case 完整差分版）。

## 8.5 对外材料

- 公开复现 notebook：https://www.kaggle.com/code/meredith10pi/trl-1-9-2-ref-adapter-silent-no-op-repro
- **issue（已提交）**：https://github.com/huggingface/trl/issues/6700
- **PR（已提交）**：https://github.com/huggingface/trl/pull/6701（修复 = `docs/trl_fix.patch`，含回归测试）
- 博客（中文，本地预览中，未发布）：pilog `notes/ml/trl-1.9.2-grpo-ref-adapter-silent-noop.md`
- issue 草稿存档：`docs/trl_issue_draft.md`（按 trl `.github/ISSUE_TEMPLATE/bug-report.yml` 格式）
- PR 草稿存档：`docs/trl_pr_draft.md`（按 trl `.github/PULL_REQUEST_TEMPLATE.md` 格式）
- 修复补丁：`docs/trl_fix.patch`（`git apply --check` 通过）；pi 修复审查：`docs/trl_fix_review.md`；修复验证 kernel（私有）：`meredith10pi/trl-ref-adapter-fix-verification`

## 8. pi 独立交叉审查结论（2026-08-10）

使用 `pi`（`@earendil-works/pi-coding-agent`，glm-5.2:cloud）对本文档与复现脚本做了独立第二审查，报告见 `pi-cross-review-20260810-175946.md`。pi 的结论：

> **判定成立。** TRL 1.9.2 在“`PeftModel.from_pretrained(..., is_trainable=False)` + `GRPOTrainer(beta!=0)` 续训”路径上，因 `add_adapter("ref", default_config)` 把 `inference_mode=True` 透传给 PEFT `inject_adapter` 收尾逻辑，导致策略 adapter（default）被一并冻结、优化器以 0 参数创建，而 `use_adapter` 在步内临时翻 `requires_grad` 使指标看上去活跃——构成一个真实的**静默 no-op bug**。

pi 逐条核对了本文档引用的 TRL/PEFT 源码片段（与 PyPI 下载的 `trl-1.9.2` / `peft-0.20.0` 源码包逐字一致），独立推演根因链无逻辑断裂，并认可复现脚本的 2×2 差分设计（无假阳性风险）。pi 提出的三处措辞级改进已并入本文档（§3.1 补 `from_pretrained` 行号、§3.3 明确“交替可训练”、关联 #3031 链接）。pi 唯一未在本环境内完成的验证是重算 `agent_math/models/` 的 md5——该步骤已由 Codex 在 2026-08-10 用本地下载的权重复核通过（11 组 no-op 全部一致、5 组修复后全部不同）。
