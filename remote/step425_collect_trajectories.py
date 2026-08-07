"""Collect full multi-turn agent trajectories for the showcase page.

Usage:
  python step425_collect_trajectories.py --adapter <peft_dir|None> --tag base \
      --queries easy,multi,hard,multitool --out trajectories.json
"""
import argparse
import json
import math
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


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


TOOL_MAP = {"calculator": calculator, "currency_converter": currency_converter, "unit_converter": unit_converter}


def extract_tool_call(text):
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
        return d.get("name"), d.get("arguments", {})
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--queries", default="easy,multi,hard,multitool")
    ap.add_argument("--out", default="/mnt/data/projects/chap11/results/agent_math/trajectories.json")
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--max-rounds", type=int, default=6)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.adapter or "/mnt/data/models/Qwen3-0.6B", trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        "/mnt/data/models/Qwen3-0.6B", trust_remote_code=True,
        dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda:0").eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()

    selected = []
    wanted = args.queries.split(",")
    DATA = "/mnt/data/projects/chap11/agent_math/data"
    if "easy" in wanted:
        rows = [json.loads(l) for l in open(f"{DATA}/test.jsonl")]
        selected += [("easy", r) for r in rows[:2]]
    if "multi" in wanted:
        rows = [json.loads(l) for l in open(f"{DATA}/test_multistep.jsonl")]
        selected += [("multi", r) for r in rows[:2]]
    if "hard" in wanted:
        rows = [json.loads(l) for l in open(f"{DATA}/test_hard.jsonl")]
        selected += [("hard", r) for r in rows[:2]]
    if "multitool" in wanted:
        rows = [json.loads(l) for l in open(f"{DATA}/test_multitool.jsonl")]
        selected += [("multitool", r) for r in rows[:2]]
    if "longchain" in wanted:
        rows = [json.loads(l) for l in open(f"{DATA}/test_longchain.jsonl")]
        selected += [("longchain", r) for r in rows[:2]]
    if "planning" in wanted:
        rows = [json.loads(l) for l in open(f"{DATA}/test_planning.jsonl")]
        selected += [("planning", r) for r in rows[:2]]

    out = {"tag": args.tag, "trajectories": []}
    for kind, r in selected:
        tools = [calculator, currency_converter, unit_converter] if kind in ("multitool", "planning") else [calculator]
        msgs = [{"role": "user", "content": r["query"] +
                 ("\nUse the tools to work step by step." if kind in ("multitool", "planning") else "\nUse the calculator tool.")}]
        traj = {"kind": kind, "query": r["query"], "expected": r["answer"], "turns": []}
        done = False
        for _ in range(args.max_rounds):
            prompt = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)
            inp = tok([prompt], return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                out_ids = model.generate(
                    **inp, max_new_tokens=args.max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                )
            gen = tok.decode(out_ids[0][inp["input_ids"][0].shape[0]:], skip_special_tokens=False)
            call = extract_tool_call(gen)
            if call is None:
                traj["turns"].append({"role": "assistant", "content": gen})
                done = True
                break
            name, argd = call
            clean = gen.split("</tool_call>")[0] + "</tool_call>"
            traj["turns"].append({"role": "assistant", "content": clean, "tool": name, "args": argd})
            fn = TOOL_MAP.get(name)
            if fn is None:
                traj["turns"].append({"role": "tool", "content": "ERROR: unknown tool"})
                done = True
                break
            try:
                result = str(fn(**argd))
            except Exception as e:
                result = f"ERROR: {e}"
            traj["turns"].append({"role": "tool", "content": result})
            msgs.append({"role": "assistant", "content": clean})
            msgs.append({"role": "tool", "content": result, "tool_call_id": "call_1"})
        if not done:
            traj["turns"].append({"role": "assistant", "content": "(max rounds reached)"})
        out["trajectories"].append(traj)
        print(f"[{args.tag}] {kind}: {len(traj['turns'])} turns", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("TRAJECTORIES_SAVED", args.out)


if __name__ == "__main__":
    main()
