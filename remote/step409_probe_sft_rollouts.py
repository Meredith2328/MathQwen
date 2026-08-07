"""Probe SFT-warmup rollouts at GRPO sampling settings to diagnose exploration."""
import json
import math
import os
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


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


def run_rollout(tok, model, query, temp=1.2, top_p=0.95):
    msgs = [{"role": "user", "content": query + "\nUse the calculator tool."}]
    full = ""
    for _ in range(6):
        prompt = tok.apply_chat_template(msgs, tools=[calculator], tokenize=False, add_generation_prompt=True)
        inp = tok([prompt], return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out = model.generate(
                **inp, max_new_tokens=200, do_sample=True, temperature=temp, top_p=top_p,
                pad_token_id=tok.pad_token_id,
            )
        gen = tok.decode(out[0][inp["input_ids"][0].shape[0]:], skip_special_tokens=False)
        full += gen
        calls = extract_tool_calls(gen)
        if not calls:
            break
        name, argd = calls[-1]
        if name == "calculator" and isinstance(argd, dict) and argd.get("expression"):
            try:
                result = calculator(argd["expression"])
            except Exception:
                result = "ERROR"
            clean = gen.split("</tool_call>")[0] + "</tool_call>"
            msgs.append({"role": "assistant", "content": clean})
            msgs.append({"role": "tool", "content": result, "tool_call_id": "call_1"})
        else:
            break
    return full


tok = AutoTokenizer.from_pretrained("/mnt/data/models/Qwen3-0.6B", trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    "/mnt/data/models/Qwen3-0.6B", trust_remote_code=True,
    dtype=torch.bfloat16, attn_implementation="sdpa",
).to("cuda:0").eval()
model = PeftModel.from_pretrained(model, "/mnt/data/projects/chap11/agent_math/models/agent_sft_multistep")
model.eval()

rows = [json.loads(l) for l in open("/mnt/data/projects/chap11/agent_math/data/train_multistep.jsonl")][:3]
for r in rows:
    print("=" * 70)
    print("QUERY:", r["query"][:120])
    print("STEPS:", [(s["expression"], s["value"]) for s in r["steps"]])
    for k in range(3):
        print(f"--- rollout {k} ---")
        print(run_rollout(tok, model, r["query"])[:900].replace("\n", " "))
    print()
