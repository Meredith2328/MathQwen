"""Multi-turn calculator-agent eval: tool-call rate, tool-call correctness, final answer accuracy."""
import argparse
import json
import math
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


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
    # after last tool_response, find the final numeric answer
    parts = re.split(r"<tool_response>.*?</tool_response>", text, flags=re.DOTALL)
    tail = parts[-1]
    nums = re.findall(r"[-+]?\d[\d,]*", tail)
    if nums:
        return nums[-1].replace(",", "")
    # fallback: last number in whole text
    nums = re.findall(r"[-+]?\d[\d,]*", text)
    return nums[-1].replace(",", "") if nums else None


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
ap.add_argument("--adapter", default=None)
ap.add_argument("--data", default="/mnt/data/projects/chap11/agent_math/data/test.jsonl")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--max-new", type=int, default=320)
ap.add_argument("--out", default=None)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.adapter or args.model, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                                             dtype=torch.bfloat16, attn_implementation="sdpa",
                                             device_map="auto").eval()
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

rows = [json.loads(l) for l in open(args.data)][: args.n]


def run_agent(query, max_rounds=3):
    msgs = [{"role": "user", "content": query + "\nUse the calculator tool."}]
    calls = []
    for _ in range(max_rounds):
        prompt = tok.apply_chat_template(msgs, tools=[calculator], tokenize=False, add_generation_prompt=True)
        inp = tok([prompt], return_tensors="pt").to("cuda")
        out = model.generate(**inp, max_new_tokens=args.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0][inp["input_ids"][0].shape[0]:], skip_special_tokens=False)
        call = extract_tool_call(gen)
        if call is None:
            return gen, calls
        name, argsd = call
        calls.append((name, argsd))
        if name == "calculator":
            try:
                result = calculator(argsd.get("expression", ""))
            except Exception:
                result = "ERROR"
            clean = gen.split("</tool_call>")[0] + "</tool_call>"
            msgs.append({"role": "assistant", "content": clean})
            msgs.append({"role": "tool", "content": result, "tool_call_id": "call_1"})
        else:
            return gen, calls
    return gen, calls


tool_ok = final_ok = solved = 0
per = []
for i, r in enumerate(rows):
    gen, calls = run_agent(r["query"])
    expected = float(r["answer"])
    has_tool = any(name == "calculator" for name, _ in calls)
    # tool-call correctness: expression evaluates to expected
    expr_ok = False
    for name, argsd in calls:
        if name == "calculator":
            try:
                expr_ok = abs(float(calculator(argsd.get("expression", ""))) - expected) < 1e-4
            except Exception:
                pass
    ans = extract_final_answer(gen)
    ans_ok = False
    if ans is not None:
        try:
            ans_ok = abs(float(ans) - expected) < 1e-4
        except Exception:
            pass
    tool_ok += int(has_tool)
    final_ok += int(ans_ok)
    solved += int(expr_ok and ans_ok)
    per.append({"query": r["query"], "expected": r["answer"], "tool_called": has_tool,
                "expr_ok": expr_ok, "final_ok": ans_ok, "gen": gen[:400], "calls": calls})
    print(f"{i+1}/{len(rows)} tool={tool_ok/(i+1):.3f} final={final_ok/(i+1):.3f} solved={solved/(i+1):.3f}", flush=True)

n = len(rows)
res = {"num_samples": n, "tool_call_rate": tool_ok / n, "final_answer_accuracy": final_ok / n,
       "solved_accuracy": solved / n, "per_sample": per}
if args.out:
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "per_sample"}, indent=2))
