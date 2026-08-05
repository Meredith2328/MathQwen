"""Agentic GRPO smoke: teach Qwen3-0.6B function calling (12 tools) via GRPO."""
import argparse
import json
import os
import re

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
ap.add_argument("--data", default="/mnt/data/projects/chap11/agent/data/train.jsonl")
ap.add_argument("--out", default="/mnt/data/projects/chap11/agent/models/agent_grpo")
ap.add_argument("--max-steps", type=int, default=4)
ap.add_argument("--n-train", type=int, default=160)
ap.add_argument("--exp", default="agent_grpo_smoke")
ap.add_argument("--wandb", action="store_true")
args = ap.parse_args()

PROMPT_TMPL = (
    "You are a helpful assistant that can call tools. Available tools:\n{tools}\n"
    "User request: {query}\n"
    'Output ONLY a single JSON tool call in this exact format: {{"name": "<tool_name>", "arguments": {{...}}}}'
)


def reward_fn(prompts, completions, **kwargs):
    rewards = []
    for c in completions:
        text = c if isinstance(c, str) else c[0] if isinstance(c, list) else str(c)
        m = re.search(r"\{.*\}", text, re.DOTALL)
        r = 0.0
        if m:
            try:
                d = json.loads(m.group(0))
                if "name" in d:
                    r += 0.4
                if isinstance(d.get("arguments"), dict) and d["arguments"]:
                    r += 0.4
                if "name" in d and isinstance(d.get("arguments"), dict):
                    r += 0.2
            except Exception:
                r = 0.0
        rewards.append(r)
    return rewards


ds = load_dataset("json", data_files=args.data, split="train").select(range(min(args.n_train, 400)))


def fmt(row):
    return {"prompt": PROMPT_TMPL.format(tools=row["tools"], query=row["query"])}


ds = ds.map(fmt).remove_columns([c for c in ds.column_names if c != "prompt"])

tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    args.model, trust_remote_code=True, dtype=torch.bfloat16,
    attn_implementation="sdpa", use_cache=False,
)

lora = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
)

cfg = GRPOConfig(
    output_dir=args.out,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=1,
    learning_rate=1e-6,
    beta=0.001,
    num_generations=8,
    max_completion_length=128,
    max_steps=args.max_steps,
    logging_steps=1,
    save_steps=10,
    save_total_limit=1,
    bf16=True,
    gradient_checkpointing=True,
    optim="adamw_torch",
    report_to="wandb" if args.wandb else "none",
    run_name=args.exp,
    seed=42,
)

trainer = GRPOTrainer(
    model=model,
    reward_funcs=[reward_fn],
    args=cfg,
    train_dataset=ds,
    processing_class=tok,
    peft_config=lora,
)
trainer.train()
trainer.save_model(args.out)
print("AGENT_GRPO_SMOKE_OK")
