"""Agentic RL (GRPO) on multi-step calculator tasks with process rewards.

Improvements vs the first GRPO run:
  * starts from an SFT warmup adapter (optional but recommended)
  * process reward: +0.6 * (correct tool steps / total steps) + 0.3 * correct
    final answer + 0.1 * valid tool-call format  (cap 1.0)
  * longer max_completion_length (1024) and explicit tool-loop budget (8)
  * stronger KL coefficient (beta) to avoid drifting from the warmup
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


def parse_completion(c):
    """Parse a TRL completion (message list or string) into tool calls, tool results, and text."""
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


def make_reward_fn(reward_mode="process"):
    def reward_fn(prompts, completions, answer=None, steps=None, **kwargs):
        answers = answer if answer is not None else [None] * len(completions)
        stepss = steps if steps is not None else [None] * len(completions)
        rewards = []
        for c, expected, step_plan in zip(completions, answers, stepss):
            calls, tool_results, text = parse_completion(c)
            if not calls:  # fallback: parse from raw text if structure was flattened
                calls = extract_tool_calls(text)
            r = 0.0
            if calls:
                r += 0.1  # valid tool-call format
            # process reward: how many required steps were executed correctly
            n_total = len(step_plan) if step_plan else 0
            if reward_mode == "process" and n_total:
                correct = 0
                seen = set()
                expected_vals = [str(s.get("value")) for s in step_plan]
                for _, argd in calls:
                    if not isinstance(argd, dict):
                        continue
                    expr = argd.get("expression", "")
                    if not expr:
                        continue
                    try:
                        val = float(calculator(expr))
                    except Exception:
                        continue
                    for exp_val in expected_vals:
                        try:
                            if abs(val - float(exp_val)) < 1e-4 and exp_val not in seen:
                                seen.add(exp_val)
                                correct += 1
                                break
                        except Exception:
                            continue
                r += 0.6 * (correct / n_total)
            ans = extract_final_answer(text)
            final_ok = False
            if ans is not None and expected is not None:
                try:
                    if abs(float(ans) - float(expected)) < 1e-4:
                        final_ok = True
                except Exception:
                    pass
            if reward_mode == "outcome":
                r = 1.0 if final_ok else (0.1 if calls else 0.0)
            elif final_ok:
                r += 0.3
            rewards.append(min(1.0, r))
            if os.environ.get("TRL_DEBUG_COMPLETIONS") and len(rewards) == 1:
                print("DBG COMP_STRUCT:", repr(completions[0])[:1200], flush=True)
                print("DBG text:", repr(text[:500]), flush=True)
                print("DBG calls:", calls, flush=True)
                print("DBG n_total:", n_total,
                      "expected_vals:", [str(s.get("value")) for s in (step_plan or [])], flush=True)
                print("DBG ans:", ans, "expected:", expected, "reward:", min(1.0, r), flush=True)
        return rewards
    return reward_fn


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
ap.add_argument("--init-adapter", default="/mnt/data/projects/chap11/agent_math/models/agent_sft_multistep")
ap.add_argument("--data", default="/mnt/data/projects/chap11/agent_math/data/train_multistep.jsonl")
ap.add_argument("--out", default="/mnt/data/projects/chap11/agent_math/models/agent_grpo_multistep")
ap.add_argument("--max-steps", type=int, default=60)
ap.add_argument("--n-train", type=int, default=400)
ap.add_argument("--exp", default="agent_grpo_multistep")
ap.add_argument("--reward-mode", choices=["process", "outcome"], default="process")
ap.add_argument("--num-gen", type=int, default=16)
ap.add_argument("--temperature", type=float, default=1.2)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--beta", type=float, default=0.01)
ap.add_argument("--lr", type=float, default=5e-6)
ap.add_argument("--max-completion", type=int, default=1024)
ap.add_argument("--max-tool-iterations", type=int, default=8)
ap.add_argument("--per-device-batch", type=int, default=4)
ap.add_argument("--wandb", action="store_true")
args = ap.parse_args()

ds = load_dataset("json", data_files=args.data, split="train").select(range(min(args.n_train, 400)))


def fmt(row):
    return {
        "prompt": [{"role": "user", "content": row["query"] + "\nUse the calculator tool."}],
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
    per_device_train_batch_size=args.per_device_batch,
    generation_batch_size=args.num_gen,
    gradient_accumulation_steps=1,
    learning_rate=args.lr,
    beta=args.beta,
    num_generations=args.num_gen,
    max_completion_length=args.max_completion,
    max_tool_calling_iterations=args.max_tool_iterations,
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
    reward_funcs=[make_reward_fn(args.reward_mode)],
    args=cfg,
    train_dataset=ds,
    processing_class=tok,
    peft_config=peft_config,
    tools=[calculator],
)
trainer.train()
trainer.save_model(args.out)
print("AGENT_GRPO_MULTISTEP_OK")
