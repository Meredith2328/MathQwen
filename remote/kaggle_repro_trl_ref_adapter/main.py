# -*- coding: utf-8 -*-
"""
Minimal reproduction: TRL 1.9.2 GRPOTrainer silently does nothing when you
continue training from a LoRA adapter loaded with:

    model = PeftModel.from_pretrained(base, adapter)   # is_trainable=False

Symptoms: training runs to completion, loss / reward / grad_norm all look
alive, but the optimizer is created with ZERO parameters and the saved adapter
is byte-identical (md5) to the initial adapter.

Root cause (one paragraph):
  With beta != 0, GRPOTrainer auto-creates a "ref" adapter for the KL term and
  passes it the config of the "default" adapter. That config has
  inference_mode=True (set by PeftModel.from_pretrained when is_trainable=False),
  and PEFT's inject_adapter freezes the active adapter whenever the config is in
  inference mode. So after trainer init there are no trainable parameters, and
  the optimizer ends up empty. During each step, use_adapter() temporarily
  flips requires_grad, so gradients accumulate and grad_norm is non-zero, but
  optimizer.step() updates nothing.

The control case below (is_trainable=True) runs the exact same script and
trains for real, which proves the trigger is the inference-mode load, not
anything else in the setup.

Run (CPU only, ~2 min):
    pip install trl==1.9.2 peft==0.20.0 transformers==5.14.1
    python main.py

Public notebook:
    https://www.kaggle.com/code/meredith10pi/trl-1-9-2-ref-adapter-silent-no-op-repro
"""

import hashlib
import os
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU-only reproduction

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

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


MODEL_ID = "sshleifer/tiny-gpt2"  # tiny, public, very stable

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.pad_token = tok.eos_token
tok.chat_template = (
    "{% for message in messages %}{{ message['role'] }}: "
    "{{ message['content'] }}{{ '\\n' if not loop.last else '' }}{% endfor %}"
)

lora = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["c_attn", "c_proj"],  # GPT-2 attention module names
    task_type="CAUSAL_LM",
)

# --- Step 0: create a dummy "already-fine-tuned" (SFT) adapter to continue from ---
sft = get_peft_model(AutoModelForCausalLM.from_pretrained(MODEL_ID), lora)
sft.save_pretrained("/kaggle/working/sft_adapter" if os.path.isdir("/kaggle") else "./sft_adapter")
ADAPTER = "/kaggle/working/sft_adapter" if os.path.isdir("/kaggle") else "./sft_adapter"
INIT_MD5 = md5(os.path.join(ADAPTER, "adapter_model.safetensors"))
print("initial adapter md5:", INIT_MD5[:16])

train = Dataset.from_list([
    {"prompt": "What is 2+2?", "answer": "4"},
    {"prompt": "What is 3+4?", "answer": "7"},
    {"prompt": "What is 5+5?", "answer": "10"},
    {"prompt": "What is 6*7?", "answer": "42"},
])


def reward_fn(completions, **kwargs):
    # reward in {0.0, 0.5, 1.0} based on text diversity -> non-uniform within a
    # group, so loss/reward genuinely vary from step to step even when the
    # policy weights never change (this is what makes the no-op look "alive").
    return [(len(set(c)) % 3) / 2.0 for c in completions]


def run_case(name, is_trainable):
    out = f"./out_{name}"
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=is_trainable)
    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        reward_funcs=[reward_fn],
        train_dataset=train,
        args=GRPOConfig(
            output_dir=out,
            beta=0.01,           # KL against the "ref" adapter -> triggers the buggy path
            bf16=False,
            use_cpu=True,
            per_device_train_batch_size=2,
            generation_batch_size=4,
            num_generations=4,
            max_completion_length=64,
            max_steps=4,
            logging_steps=1,
            save_steps=4,
            save_total_limit=1,
            report_to="none",
            seed=42,
        ),
    )

    n_trainable = sum(1 for p in trainer.model.parameters() if p.requires_grad)
    print(f"\n== case={name} (is_trainable={is_trainable}) ==")
    print("peft_config keys:", list(trainer.model.peft_config.keys()),
          "| inference_mode:", {k: trainer.model.peft_config[k].inference_mode for k in trainer.model.peft_config})
    print("trainable params right after trainer init:", n_trainable)

    trainer.train()
    n_opt = sum(len(g["params"]) for g in trainer.optimizer.param_groups)
    print("optimizer param count (captured at creation):", n_opt)
    for entry in trainer.state.log_history:
        if "grad_norm" in entry:
            print("last log line:", {k: entry.get(k) for k in ("loss", "grad_norm", "reward")})

    saved = os.path.join(out, "checkpoint-4", "adapter_model.safetensors")
    out_md5 = md5(saved)
    print("saved adapter md5:", out_md5[:16])
    print("saved == initial:", out_md5 == INIT_MD5)
    return {"case": name, "trainable_params": n_trainable, "optimizer_params": n_opt,
            "saved_eq_init": out_md5 == INIT_MD5}


results = [
    run_case("buggy", is_trainable=False),
    run_case("control", is_trainable=True),
]

print("\n===== SUMMARY =====")
for r in results:
    print(r)
print("buggy: optimizer_params=0 and saved==initial while loss/grad_norm are non-zero -> silent no-op.")
print("control (is_trainable=True): optimizer has params and saved != initial -> trains normally.")
