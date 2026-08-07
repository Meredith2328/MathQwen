"""Multi-call-aware agent-loop eval for the calculator task family.

The old step400 eval executes only the FIRST <tool_call> of each assistant
reply.  Models trained with TRL native tool calling often emit several calls
per reply, so that harness systematically under-scores them.  This evaluator
executes ALL <tool_call> blocks per reply (each with its own tool response).

Usage:
  python step482_eval_multicall.py --adapter <dir> --data test_hard.jsonl \
      --n 120 --max-new 512 --max-rounds 8 --out out.json
"""
import argparse
import json
import math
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


def all_calls(text):
    out = []
    for mm in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL):
        try:
            d = json.loads(mm.group(1))
            out.append((d.get("name"), d.get("arguments", {})))
        except Exception:
            continue
    return out


def extract_final_answer(text):
    parts = re.split(r"<tool_response>.*?</tool_response>", text, flags=re.DOTALL)
    tail = parts[-1]
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", tail)
    if nums:
        return nums[-1].replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "") if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default="/mnt/data/projects/chap11/agent_math/data/test_hard.jsonl")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.adapter or args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda:0").eval()
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter).eval()

    rows = [json.loads(l) for l in open(args.data)][:args.n]
    states = []
    for r in rows:
        states.append({
            "query": r["query"], "answer": r["answer"], "steps": r.get("steps"),
            "msgs": [{"role": "user", "content": r["query"] + "\nUse the calculator tool."}],
            "calls": [], "last_gen": "", "done": False,
        })

    for rnd in range(args.max_rounds):
        active = [st for st in states if not st["done"]]
        if not active:
            break
        for s in range(0, len(active), args.batch):
            chunk = active[s:s + args.batch]
            prompts = [tok.apply_chat_template(st["msgs"], tools=[calculator],
                                               tokenize=False, add_generation_prompt=True)
                       for st in chunk]
            inp = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=args.max_new, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            for i, st in enumerate(chunk):
                gen = tok.decode(out[i][inp["input_ids"][i].shape[0]:], skip_special_tokens=False)
                st["last_gen"] = gen
                cs = all_calls(gen)
                if not cs:
                    st["done"] = True
                    continue
                st["calls"].extend(cs)
                st["msgs"].append({"role": "assistant", "content": gen})
                for name, argd in cs:
                    try:
                        val = str(calculator(**argd))
                    except Exception:
                        val = "ERROR"
                    st["msgs"].append({"role": "tool", "content": val, "tool_call_id": "c"})
                if len(st["msgs"]) > 2 * args.max_rounds + 6:
                    st["done"] = True

    per = []
    for r, st in zip(rows, states):
        calls = st["calls"]
        last_gen = st["last_gen"]

        ans = extract_final_answer(last_gen)
        ok = False
        if ans is not None:
            try:
                ok = abs(float(ans) - float(r["answer"])) < 0.01
            except Exception:
                pass
        exp_vals = [str(s.get("value")) for s in (r.get("steps") or [])]
        correct = 0
        seen = set()
        for name, argd in calls:
            if not isinstance(argd, dict):
                continue
            try:
                val = str(calculator(argd.get("expression", "")))
                num = float(val)
            except Exception:
                continue
            for evv in exp_vals:
                try:
                    if abs(num - float(evv)) < 0.01 and evv not in seen:
                        seen.add(evv)
                        correct += 1
                        break
                except Exception:
                    continue
        per.append({
            "id": r.get("id"), "expected": r["answer"], "tool_calls": len(calls),
            "final_ok": ok, "step_accuracy": (correct / len(exp_vals)) if exp_vals else None,
            "gen": last_gen[:600],
        })

    n = len(per)
    summary = {
        "task": "calc_multicall", "num_samples": n,
        "tool_call_rate": round(sum(p["tool_calls"] > 0 for p in per) / n, 4),
        "final_answer_accuracy": round(sum(p["final_ok"] for p in per) / n, 4),
        "step_accuracy": round(sum(p["step_accuracy"] or 0 for p in per) / n, 4),
        "avg_calls": round(sum(p["tool_calls"] for p in per) / n, 2),
        "adapter": args.adapter,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per": per}, f, ensure_ascii=False, indent=1)
    print("MULTICALL_EVAL_OK")


if __name__ == "__main__":
    main()
