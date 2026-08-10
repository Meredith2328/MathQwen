# Draft — TRL issue (do not submit yet)

> Status: SUBMITTED — https://github.com/huggingface/trl/issues/6700 (2026-08-10)
> (以下为提交前的草稿存档，正文与 #6700 一致，仅去掉提交说明段)
> Repository: huggingface/trl · Template: `.github/ISSUE_TEMPLATE/bug-report.yml`
> Public reproduction notebook: https://www.kaggle.com/code/meredith10pi/trl-1-9-2-ref-adapter-silent-no-op-repro
> Full evidence dossier: `docs/TRL_REF_ADAPTER_BUG.md`

---

## Title

`GRPOTrainer silently no-ops (empty optimizer) when continuing from a PeftModel loaded with is_trainable=False and beta != 0`

## Body

### Problem summary

`GRPOTrainer` silently trains nothing when it is given a `PeftModel` that was loaded with `PeftModel.from_pretrained(..., is_trainable=False)` and `beta != 0`: the auto-created `ref` adapter inherits `inference_mode=True` from the default adapter's config, which makes PEFT freeze the active ("default") adapter too. The optimizer is created with **zero parameters**, yet loss / reward / grad_norm all look alive during training (per-step prompt variation + `use_adapter()` temporarily flipping `requires_grad`), so the run completes without any error or warning and the saved adapter is byte-identical to the initial one.

### Why `is_trainable=True` is NOT a sufficient fix

The simplest user-side workaround is to load the adapter with `is_trainable=True` (this is also what #3031 concluded). It does unblock training (we verified: same script, optimizer goes from 0 to 12 params and the saved adapter differs from the initial one). However, it does **not** resolve the underlying defect, and we believe a framework fix is still needed:

1. **The trap stays silent for everyone else.** `is_trainable=True` only prevents *this* run from hitting the bug. The default usage (`PeftModel.from_pretrained(...)` with no `is_trainable`) still silently no-ops with healthy-looking metrics; nothing in the framework warns or errors, so any future user or code path will hit it again.
2. **It cannot change the LoRA configuration.** Continuing with a different `r`, `target_modules`, or a new `peft_config` is impossible without merging: TRL 1.9.2 raises `ValueError` when a `PeftModel` and a `peft_config` are passed together ("Please first merge and unload the existing adapter..."). Only `merge_and_unload()` + fresh `peft_config` covers that case.
3. **The `ref`-adapter mechanism remains fragile.** Even with `is_trainable=True`, TRL still creates a `ref` adapter copy; whether it stays frozen depends on current PEFT behavior, not on an explicit TRL guarantee. The framework should freeze it explicitly (and fail fast when nothing is trainable) so this class of failure cannot recur.
4. **The default behavior is a footgun.** Until the framework either raises or auto-handles trainability, users following the documented "continue from a fine-tuned adapter" flow will keep getting burned silently.

### Reproduction

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

model_id = "sshleifer/tiny-gpt2"

tok = AutoTokenizer.from_pretrained(model_id)
tok.pad_token = tok.eos_token
tok.chat_template = (
    "{% for message in messages %}{{ message['role'] }}: "
    "{{ message['content'] }}{{ '\\n' if not loop.last else '' }}{% endfor %}"
)

lora = LoraConfig(r=8, lora_alpha=16, target_modules=["c_attn", "c_proj"], task_type="CAUSAL_LM")

# 0) create a dummy "already fine-tuned" adapter to continue from
sft = get_peft_model(AutoModelForCausalLM.from_pretrained(model_id), lora)
sft.save_pretrained("./sft_adapter")

# 1) load it WITHOUT is_trainable=True (this is the default)
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(model_id), "./sft_adapter")

train = Dataset.from_list([
    {"prompt": "What is 2+2?", "answer": "4"},
    {"prompt": "What is 3+4?", "answer": "7"},
])


def reward_fn(completions, **kwargs):
    return [(len(set(c)) % 3) / 2.0 for c in completions]  # non-uniform rewards


trainer = GRPOTrainer(
    model=model,
    processing_class=tok,
    reward_funcs=[reward_fn],
    train_dataset=train,
    args=GRPOConfig(
        output_dir="./out",
        beta=0.01,  # beta != 0 triggers the buggy path
        per_device_train_batch_size=1,
        generation_batch_size=4,
        num_generations=4,
        max_completion_length=64,
        max_steps=4,
        logging_steps=1,
        save_steps=4,
        report_to="none",
        seed=42,
    ),
)

print("trainable params after trainer init:",
      sum(1 for p in trainer.model.parameters() if p.requires_grad))

trainer.train()

print("optimizer param count (captured at creation):",
      sum(len(g["params"]) for g in trainer.optimizer.param_groups))
```

outputs:

```text
trainable params after trainer init: 0
optimizer param count (captured at creation): 0
{'loss': '-0.26', 'grad_norm': '0.001', 'reward': '0.625', ...}   # metrics look alive
```

And the saved adapter (`out/checkpoint-4/adapter_model.safetensors`) is **byte-identical (md5)** to `sft_adapter/adapter_model.safetensors`.

Control: loading with `PeftModel.from_pretrained(..., is_trainable=True)` gives `optimizer param count: 12` and a saved adapter that differs from the initial one — i.e. the exact same script trains for real.

Full runnable reproduction (CPU only, ~2 min): https://www.kaggle.com/code/meredith10pi/trl-1-9-2-ref-adapter-silent-no-op-repro

### System Info

```text
trl==1.9.2
peft==0.20.0
transformers==5.14.1
torch==2.9.0+cu128 (also reproduced with torch==2.10.0+cpu)
accelerate==1.14.0
datasets==5.0.1
Python 3.10/3.12, Linux (reproduced on a single CPU process and on 2x RTX 5090 with accelerate multi-GPU)
```

### Checklist

- [x] I have checked that my issue isn't already filed (see [open issues](https://github.com/huggingface/trl/issues?q=is%3Aissue))
- [x] I have included my system information
- [x] Any code provided is minimal, complete, and reproducible ([more on MREs](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-and-highlighting-code-blocks))
- [x] Any code provided is properly formatted in code blocks, (no screenshot, [more on code blocks](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-and-highlighting-code-blocks))
- [x] Any traceback provided is complete

---

## Notes for the submitter (remove before opening)

- Related but different: https://github.com/huggingface/trl/issues/3031 (same trigger, closed as "not a bug" because the symptom there was a flat reward / zero trainable params; here the metrics all move, so the no-op is invisible without hashing the weights).
- Root cause (verified against trl-1.9.2 and peft-0.20.0 sources): with `beta != 0`, `GRPOTrainer` auto-creates a "ref" adapter via `model.add_adapter("ref", default_config)`; `default_config.inference_mode` is `True` after an `is_trainable=False` load, and PEFT's `inject_adapter` freezes the active ("default") adapter whenever the config is in inference mode. The optimizer is then created with 0 parameters. During training, `use_adapter()` temporarily flips `requires_grad`, so gradients accumulate and `grad_norm` is non-zero, but `optimizer.step()` updates nothing.
- Suggested fix (see PR draft `docs/trl_pr_draft.md`): freeze the "ref" adapter explicitly and raise a clear error if the policy adapter has no trainable parameters.
