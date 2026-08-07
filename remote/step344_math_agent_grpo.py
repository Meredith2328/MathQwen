"""Agentic RL: GRPO multi-turn calculator agent on Qwen3-0.6B (TRL tools support)."""
import argparse
import json
import math
import os
import re

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression.

    Args:
        expression: The arithmetic expression to evaluate, e.g. "123*456".
    """
    return str(eval(expression, {"__builtins__": {}}, math.__dict__))


def extract_tool_call(text):
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
        return d.get("name"), d.get("arguments", {})
    except Exception:
        return None


def extract_final_answer(text):
    parts = re.split(r"<tool_response>.*?</tool_response>", text, flags=re.DOTALL)
    tail = parts[-1]
    nums = re.findall(r"[-+]?\d[\d,]*", tail)
    if nums:
        return nums[-1].replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*", text)
    return nums[-1].replace(",", "") if nums else None


def to_text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        return c.get("content", "") if isinstance(c.get("content"), str) else str(c)
    if isinstance(c, list):
        parts = []
        for item in c:
            if isinstance(item, dict):
                parts.append(item.get("content", "") if isinstance(item.get("content"), str) else str(item))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(c)


def reward_fn(prompts, completions, answer=None, **kwargs):
    answers = answer if answer is not None else [None] * len(completions)
    rewards = []
    for c, expected in zip(completions, answers):
        text = to_text(c)
        r = 0.0
        call = extract_tool_call(text)
        if call is not None:
            r = 0.2  # format: valid tool call
            name, argsd = call
            if name == "calculator" and isinstance(argsd, dict) and argsd.get("expression"):
                r = 0.5  # right tool + expression
                try:
                    val = float(calculator(argsd["expression"]))
                    if expected is not None and abs(val - float(expected)) < 1e-4:
                        r = 0.8
                except Exception:
                    pass
        ans = extract_final_answer(text)
        if ans is not None and expected is not None:
            try:
                if abs(float(ans) - float(expected)) < 1e-4:
                    r = 1.0
            except Exception:
                pass
        rewards.append(r)
    return rewards


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
ap.add_argument("--data", default="/mnt/data/projects/chap11/agent_math/data/train.jsonl")
ap.add_argument("--out", default="/mnt/data/projects/chap11/agent_math/models/agent_math_grpo")
ap.add_argument("--max-steps", type=int, default=60)
ap.add_argument("--n-train", type=int, default=300)
ap.add_argument("--exp", default="agent_math_grpo")
ap.add_argument("--wandb", action="store_true")
args = ap.parse_args()

ds = load_dataset("json", data_files=args.data, split="train").select(range(min(args.n_train, 300)))


def fmt(row):
    return {"prompt": [{"role": "user", "content": row["query"] + "\nUse the calculator tool."}],
            "answer": row["answer"]}


ds = ds.map(fmt).remove_columns([c for c in ds.column_names if c not in ("prompt", "answer")])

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
    generation_batch_size=8,
    gradient_accumulation_steps=1,
    learning_rate=1e-6,
    beta=0.001,
    num_generations=8,
    max_completion_length=512,
    max_steps=args.max_steps,
    logging_steps=1,
    save_steps=30,
    save_total_limit=1,
    bf16=True,
    gradient_checkpointing=True,
    optim="adamw_torch",
    report_to="wandb" if args.wandb else "none",
    run_name=args.exp,
    seed=42,
    temperature=0.9,
)
trainer = GRPOTrainer(
    model=model,
    reward_funcs=[reward_fn],
    args=cfg,
    train_dataset=ds,
    processing_class=tok,
    peft_config=lora,
    tools=[calculator],
)
trainer.train()
trainer.save_model(args.out)
print("AGENT_MATH_GRPO_OK")
