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


def reward_fn(prompts, completions, tool=None, args=None, **kwargs):
    rewards = []
    tools = tool if tool is not None else [None] * len(completions)
    argss = args if args is not None else [None] * len(completions)
    for c, exp_tool, exp_args in zip(completions, tools, argss):
        text = c if isinstance(c, str) else c[0] if isinstance(c, list) else str(c)
        r = 0.0
        name_ok = arg_ok = False
        decoder = json.JSONDecoder()
        for m in re.finditer(r"\{", text):
            try:
                d, _ = decoder.raw_decode(text[m.start():])
                if not isinstance(d, dict):
                    continue
                if "name" in d:
                    r = max(r, 0.2)  # format: valid JSON with name field
                got_args = d.get("arguments")
                if exp_tool is not None:
                    name_ok = str(d.get("name", "")).strip().lower() == str(exp_tool).strip().lower()
                    r = max(r, 0.4 if name_ok else 0.0)
                if exp_args is not None and isinstance(got_args, dict):
                    arg_ok = all(str(got_args.get(k, "")).strip().lower() == str(v).strip().lower()
                                 for k, v in exp_args.items())
                    r = max(r, 0.4 if arg_ok else 0.0)
                if name_ok and arg_ok:
                    r = max(r, 1.0)
                break
            except Exception:
                continue
        rewards.append(r)
    return rewards


ds = load_dataset("json", data_files=args.data, split="train").select(range(min(args.n_train, 400)))


def fmt(row):
    return {"prompt": PROMPT_TMPL.format(tools=row["tools"], query=row["query"])}


ds = ds.map(fmt).remove_columns([c for c in ds.column_names if c not in ("prompt", "tool", "args")])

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
