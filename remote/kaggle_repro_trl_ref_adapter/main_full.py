# -*- coding: utf-8 -*-
"""
Reproduction: TRL 1.9.2 "ref adapter" silent no-op
===================================================
Claim under test:
  Loading a pre-trained PEFT adapter with
      PeftModel.from_pretrained(base, adapter)          # is_trainable defaults to False
      model.enable_adapter_layers()                     # what our real script did
  and training GRPO with beta != 0 -> the optimizer is created with ZERO params,
  so NOTHING is ever updated, while loss / reward / grad_norm all look alive
  (loss & reward vary because each step samples different prompts; grad_norm is
  non-zero because use_adapter() temporarily flips requires_grad during the step).
  The saved "default" adapter stays byte-identical to the initial adapter.

Cases:
  buggy_real : exact mirror of our Aug-6 script (from_pretrained + enable_adapter_layers)
  buggy_plain: from_pretrained WITHOUT enable_adapter_layers
  trainable  : #3031 suggested fix (is_trainable=True)
  merge      : our production fix (merge_and_unload + fresh LoRA via peft_config)
"""
import hashlib
import os
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU-only repro

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q",
     "trl==1.9.2", "peft==0.20.0", "transformers==5.14.1"]
)
# Kaggle base image ships torchao 0.10.0, which peft 0.20.0 rejects.
subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"])

import torch  # noqa: E402
import transformers  # noqa: E402
import trl  # noqa: E402
import peft  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import LoraConfig, get_peft_model, PeftModel  # noqa: E402
from datasets import Dataset  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

print("torch:", torch.__version__)
print("transformers:", transformers.__version__, "| trl:", trl.__version__, "| peft:", peft.__version__)

MODEL_ID = "hf-internal-testing/tiny-random-Qwen2ForCausalLM"
FALLBACK_ID = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_tokenizer():
    try:
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
    except Exception:
        tok = AutoTokenizer.from_pretrained(FALLBACK_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if tok.chat_template is None:
        tok.chat_template = (
            "{% for message in messages %}{{ message['role'] }}: "
            "{{ message['content'] }}{{ '\\n' if not loop.last else '' }}{% endfor %}"
        )
    return tok


def get_model():
    try:
        return AutoModelForCausalLM.from_pretrained(MODEL_ID)
    except Exception:
        return AutoModelForCausalLM.from_pretrained(FALLBACK_ID)


tok = get_tokenizer()
lora = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

# --- create a fake "SFT" adapter to continue from ---
sft = get_peft_model(get_model(), lora)
sft.save_pretrained("/kaggle/working/sft_adapter")
sft_sha = md5("/kaggle/working/sft_adapter/adapter_model.safetensors")
print("SFT adapter md5:", sft_sha[:16])

train = Dataset.from_list([
    {"prompt": "What is 2+2? Explain step by step.", "answer": "4"},
    {"prompt": "What is 3+4? Explain step by step.", "answer": "7"},
    {"prompt": "What is 5+5? Explain step by step.", "answer": "10"},
    {"prompt": "What is 6*7? Explain step by step.", "answer": "42"},
    {"prompt": "What is 8/2? Explain step by step.", "answer": "4"},
    {"prompt": "What is 9-3? Explain step by step.", "answer": "6"},
])


def reward_fn(completions, **kwargs):
    # reward = (unique-char count mod 3) / 2 -> values in {0.0, 0.5, 1.0},
    # guaranteed non-uniform across the group even when every completion hits
    # max length, so per-step reward/loss genuinely varies even if the policy
    # weights never change (this is what makes the no-op look "alive").
    return [(len(set(c)) % 3) / 2.0 for c in completions]


def make_config(out):
    return GRPOConfig(
        output_dir=out,
        beta=0.01,
        bf16=False,
        use_cpu=True,
        per_device_train_batch_size=2,
        generation_batch_size=8,
        num_generations=8,
        max_completion_length=64,
        max_steps=4,
        logging_steps=1,
        save_steps=4,
        save_total_limit=1,
        report_to="none",
        seed=42,
    )


def snapshot_adapter(model, name):
    return {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if f".{name}." in n and ("lora" in n)
    }


def run_case(name, init_mode):
    out = f"/kaggle/working/out_{name}"
    base = get_model()
    if init_mode == "buggy_real":  # exact mirror of our real Aug-6 script
        model = PeftModel.from_pretrained(base, "/kaggle/working/sft_adapter")
        model.enable_adapter_layers()
        trainer = GRPOTrainer(model=model, processing_class=tok, args=make_config(out),
                              reward_funcs=[reward_fn], train_dataset=train)
    elif init_mode == "buggy_plain":  # same but WITHOUT enable_adapter_layers
        model = PeftModel.from_pretrained(base, "/kaggle/working/sft_adapter")
        trainer = GRPOTrainer(model=model, processing_class=tok, args=make_config(out),
                              reward_funcs=[reward_fn], train_dataset=train)
    elif init_mode == "trainable":  # #3031 suggested fix
        model = PeftModel.from_pretrained(base, "/kaggle/working/sft_adapter", is_trainable=True)
        trainer = GRPOTrainer(model=model, processing_class=tok, args=make_config(out),
                              reward_funcs=[reward_fn], train_dataset=train)
    elif init_mode == "merge":  # our production fix
        warm = PeftModel.from_pretrained(base, "/kaggle/working/sft_adapter")
        model = warm.merge_and_unload()
        trainer = GRPOTrainer(model=model, processing_class=tok, args=make_config(out),
                              reward_funcs=[reward_fn], train_dataset=train, peft_config=lora)
    else:
        raise ValueError(init_mode)

    print(f"\n===== case={name} (init_mode={init_mode}) =====")
    trainable_init = [(n, tuple(p.shape)) for n, p in trainer.model.named_parameters() if p.requires_grad]
    print("trainable params right after trainer init:", len(trainable_init))
    for n, s in trainable_init:
        print("   ", n, s)
    print("active adapter:", trainer.model.active_adapter)
    print("peft_config keys:", list(trainer.model.peft_config.keys()))
    for k in trainer.model.peft_config:
        print(f"   config[{k}].inference_mode =", trainer.model.peft_config[k].inference_mode)

    ref_before = snapshot_adapter(trainer.model, "ref") if "ref" in trainer.model.peft_config else {}
    default_before = snapshot_adapter(trainer.model, "default")

    trainer.train()

    for entry in trainer.state.log_history:
        keys = {k: v for k, v in entry.items() if k in ("loss", "grad_norm", "reward", "kl")}
        if keys:
            print("log:", keys)

    # the smoking gun: how many parameters did the optimizer actually get?
    n_opt_params = 0
    if trainer.optimizer is not None:
        n_opt_params = sum(len(g["params"]) for g in trainer.optimizer.param_groups)
    print("optimizer param count (captured at creation):", n_opt_params)

    ref_changed = default_changed = None
    if ref_before:
        ref_changed = any(not torch.equal(ref_before[n], p.detach())
                          for n, p in trainer.model.named_parameters() if n in ref_before)
    default_changed = any(not torch.equal(default_before[n], p.detach())
                          for n, p in trainer.model.named_parameters() if n in default_before)
    print("default adapter params changed during training:", default_changed)
    if ref_changed is not None:
        print("ref     adapter params changed during training:", ref_changed)

    safetensors = []
    for root, _, files in os.walk(out):
        for f in files:
            if f == "adapter_model.safetensors":
                safetensors.append(os.path.join(root, f))
    if not safetensors:
        raise FileNotFoundError(f"no adapter_model.safetensors under {out}")
    candidates = [p for p in safetensors if "/ref/" not in p]
    if not candidates:
        candidates = safetensors
    candidates.sort(key=os.path.getmtime)
    saved_file = candidates[-1]
    out_sha = md5(saved_file)
    print("saved file:", saved_file)

    # gradients accumulated but never applied? (the smoking gun for the no-op)
    grads_nonzero = False
    for n, p in trainer.model.named_parameters():
        if p.grad is not None and p.grad.abs().sum().item() > 0:
            grads_nonzero = True
            break
    print("any parameter has non-zero .grad after training:", grads_nonzero)

    print("init adapter md5 :", sft_sha[:16])
    print("saved adapter md5:", out_sha[:16])
    print("saved == init:", out_sha == sft_sha)
    return {"case": name, "saved_eq_init": out_sha == sft_sha,
            "default_changed": default_changed, "ref_changed": ref_changed,
            "optimizer_params": n_opt_params}


results = [
    run_case("buggy_real", "buggy_real"),
    run_case("buggy_plain", "buggy_plain"),
    run_case("trainable", "trainable"),
    run_case("merge", "merge"),
]

print("\n===== SUMMARY =====")
for r in results:
    print(r)
print("buggy_real expected: optimizer_params=0, saved==init=True, default_changed=False, "
      "yet log loss/grad_norm/reward are non-zero -> silent no-op confirmed")
