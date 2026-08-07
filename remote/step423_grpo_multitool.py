"""Agentic RL (GRPO) on multi-tool tasks with process rewards.

Tools: calculator, currency_converter, unit_converter. The reward checks each
step's tool call by executing the (deterministic) tool on the call arguments.
"""
import argparse
import json
import math
import os
import re

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression.

    Args:
        expression: The arithmetic expression to evaluate, e.g. "123*456".
    """
    return str(eval(expression, {"__builtins__": {}}, math.__dict__))


RATES = {
    ("USD", "EUR"): 0.92, ("EUR", "USD"): 1.087, ("USD", "CNY"): 7.25, ("CNY", "USD"): 0.138,
    ("EUR", "CNY"): 7.88, ("CNY", "EUR"): 0.127, ("USD", "GBP"): 0.79, ("GBP", "USD"): 1.266,
}
UNITS = {
    ("miles", "km"): 1.60934, ("km", "m"): 1000.0, ("m", "cm"): 100.0,
    ("kg", "lb"): 2.20462, ("lb", "kg"): 0.453592, ("inch", "cm"): 2.54, ("cm", "inch"): 0.393701,
}


def currency_converter(amount: str, from_currency: str, to_currency: str) -> str:
    """Convert an amount between currencies.

    Args:
        amount: Amount to convert.
        from_currency: Source currency code.
        to_currency: Target currency code.
    """
    rate = RATES.get((from_currency.upper(), to_currency.upper()), 1.0)
    return f"{round(float(amount) * rate, 2):.2f} {to_currency.upper()}"


def unit_converter(value: str, from_unit: str, to_unit: str) -> str:
    """Convert a value between units.

    Args:
        value: Numeric value to convert.
        from_unit: Source unit.
        to_unit: Target unit.
    """
    rate = UNITS.get((from_unit.lower(), to_unit.lower()), 1.0)
    return f"{round(float(value) * rate, 6):.6f} {to_unit.lower()}"


TOOLS = [calculator, currency_converter, unit_converter]
TOOL_MAP = {t.__name__: t for t in TOOLS}


def extract_tool_calls(text):
    calls = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL):
        try:
            d = json.loads(m.group(1))
            calls.append((d.get("name"), d.get("arguments", {})))
        except Exception:
            continue
    return calls


def extract_final_answer(text):
    parts = re.split(r"<tool_response>.*?</tool_response>", text, flags=re.DOTALL)
    tail = parts[-1]
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", tail)
    if nums:
        return nums[-1].replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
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


def parse_completion(c):
    calls = []
    tool_results = []
    text_parts = []
    if isinstance(c, list):
        for msg in c:
            if not isinstance(msg, dict):
                text_parts.append(str(msg))
                continue
            role = msg.get("role")
            if role == "assistant":
                for t in msg.get("tool_calls") or []:
                    fn = t.get("function", {})
                    calls.append((fn.get("name"), fn.get("arguments", {})))
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    text_parts.append(content)
                elif isinstance(content, list):
                    text_parts.append(str(content))
                reasoning = msg.get("reasoning_content") or msg.get("thinking") or ""
                if isinstance(reasoning, str) and reasoning.strip():
                    text_parts.append(reasoning)
            elif role == "tool":
                tool_results.append(msg.get("content", ""))
            else:
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    text_parts.append(content)
    else:
        text_parts.append(to_text(c))
    return calls, tool_results, "\n".join(text_parts)


def run_tool(name, args):
    try:
        return str(TOOL_MAP[name](**args))
    except Exception:
        return None


def to_num(s):
    """Extract the first number from a tool output string like '2280.00 EUR'."""
    m = re.search(r"[-+]?\d[\d,]*\.?\d*", str(s))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except Exception:
        return None


def reward_fn(prompts, completions, answer=None, steps=None, **kwargs):
    answers = answer if answer is not None else [None] * len(completions)
    stepss = steps if steps is not None else [None] * len(completions)
    rewards = []
    for c, expected, step_plan in zip(completions, answers, stepss):
        calls, tool_results, text = parse_completion(c)
        if not calls:
            calls = extract_tool_calls(text)
        r = 0.0
        if calls:
            r += 0.1
        n_total = len(step_plan) if step_plan else 0
        if n_total:
            correct = 0
            used = set()
            for st in step_plan:
                exp_val = str(st.get("value"))
                for name, argd in calls:
                    if not isinstance(argd, dict):
                        continue
                    key = (st.get("tool"), json.dumps(argd, sort_keys=True), exp_val)
                    if key in used:
                        continue
                    out = run_tool(st["tool"], argd)
                    if out is None:
                        continue
                    try:
                        out_num = to_num(out)
                        exp_num = to_num(exp_val)
                        if out_num is not None and exp_num is not None and abs(out_num - exp_num) < 0.01:
                            used.add(key)
                            correct += 1
                            break
                    except Exception:
                        continue
            r += 0.6 * (correct / n_total)
        ans = extract_final_answer(text)
        final_ok = False
        if ans is not None and expected is not None:
            try:
                if abs(float(ans) - float(expected)) < 0.01:
                    final_ok = True
            except Exception:
                pass
        if final_ok:
            r += 0.3
        rewards.append(min(1.0, r))
    return rewards


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
ap.add_argument("--init-adapter", default="/mnt/data/projects/chap11/agent_math/models/agent_sft_multitool")
ap.add_argument("--data", default="/mnt/data/projects/chap11/agent_math/data/train_multitool.jsonl")
ap.add_argument("--out", default="/mnt/data/projects/chap11/agent_math/models/agent_grpo_multitool")
ap.add_argument("--max-steps", type=int, default=60)
ap.add_argument("--exp", default="agent_grpo_multitool")
ap.add_argument("--num-gen", type=int, default=16)
ap.add_argument("--temperature", type=float, default=1.2)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--beta", type=float, default=0.01)
ap.add_argument("--lr", type=float, default=5e-6)
ap.add_argument("--max-completion", type=int, default=1024)
ap.add_argument("--wandb", action="store_true")
args = ap.parse_args()

ds = load_dataset("json", data_files=args.data, split="train")


def fmt(row):
    return {
        "prompt": [{"role": "user", "content": row["query"] + "\nUse the tools to work step by step."}],
        "answer": row["answer"],
        "steps": row["steps"],
    }


ds = ds.map(fmt).remove_columns([c for c in ds.column_names if c not in ("prompt", "answer", "steps")])

tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    args.model, trust_remote_code=True, dtype=torch.bfloat16,
    attn_implementation="sdpa", use_cache=False,
)
peft_config = None
if args.init_adapter and args.init_adapter != "__none__":
    model = PeftModel.from_pretrained(model, args.init_adapter)
    model.enable_adapter_layers()
else:
    peft_config = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
cfg = GRPOConfig(
    output_dir=args.out,
    per_device_train_batch_size=4,
    generation_batch_size=args.num_gen,
    gradient_accumulation_steps=1,
    learning_rate=args.lr,
    beta=args.beta,
    num_generations=args.num_gen,
    max_completion_length=args.max_completion,
    max_tool_calling_iterations=8,
    max_steps=args.max_steps,
    logging_steps=1,
    save_steps=30,
    save_total_limit=2,
    bf16=True,
    gradient_checkpointing=True,
    optim="adamw_torch",
    report_to="wandb" if args.wandb else "none",
    run_name=args.exp,
    seed=42,
    temperature=args.temperature,
    top_p=args.top_p,
)
trainer = GRPOTrainer(
    model=model,
    reward_funcs=[reward_fn],
    args=cfg,
    train_dataset=ds,
    processing_class=tok,
    peft_config=peft_config,
    tools=TOOLS,
)
trainer.train()
trainer.save_model(args.out)
print("AGENT_GRPO_MULTITOOL_OK")
