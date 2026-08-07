"""Interactive agent-loop evaluation for MultiApp-Agent.

For each test instance the model is placed in a real tool-loop: the harness
parses its <tool_call> JSON, executes the tool against a deterministic State,
feeds the result back as <tool_response>, and repeats until the model stops
calling tools.  Metrics:
  * verified        -- execution-based verifier passed (final outcome)
  * step_acc        -- position-wise tool-name match vs the expert plan
  * args_acc        -- position-wise arg match (normalized) on matched steps
  * exact_plan      -- the executed tool-name sequence exactly equals the plan
  * exec_errors     -- number of tool executions that returned ERROR
  * calls / rounds  -- length of the actual trajectory
Subsets: web (held-out app), novel (new combinations of trained apps), trained.

Usage:
  python step501_ma_eval.py --model /mnt/data/models/Qwen3-0.6B \
      --adapter <path|__none__> --data <test.jsonl> --tools <tools_test.json> \
      --out <results.json> --n 120 --max-rounds 24
"""
import argparse
import json
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
from step500_ma_bench import State, execute, verify_instance

SYS_MSG = ("You are an AI agent. Solve the user's task by calling tools one at a time. "
           "Each tool call must be wrapped as <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>. "
           "After the tool response, continue with the next tool call. "
           "When the task is finished, reply with a short final message and stop.")


def extract_tool_calls(text):
    calls = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL):
        try:
            d = json.loads(m.group(1))
            calls.append((d.get("name"), d.get("arguments", {})))
        except Exception:
            continue
    return calls


def extract_tool_calls_tolerant(text):
    """Tagged calls first; also accept bare JSON objects with name+arguments
    (models sometimes emit the JSON outside the <tool_call> wrapper)."""
    calls = extract_tool_calls(text)
    seen = {(n, json.dumps(a, sort_keys=True)) for n, a in calls}
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
            if isinstance(obj, dict) and "name" in obj and isinstance(obj.get("arguments"), dict):
                key = (obj["name"], json.dumps(obj["arguments"], sort_keys=True))
                if key not in seen:
                    seen.add(key)
                    calls.append((obj["name"], obj["arguments"]))
        except Exception:
            continue
    return calls


def norm(v):
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return repr(float(v)) if isinstance(v, float) else str(v)
    return str(v).strip().lower()


def args_eq(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(args_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(args_eq(a[k], b[k]) for k in a)
    if a is None or b is None:
        return a is None and b is None
    try:
        if float(a) == float(b):
            return True
    except Exception:
        pass
    return norm(a) == norm(b)


def step_metrics(executed, plan):
    n = min(len(executed), len(plan))
    name_ok = sum(1 for i in range(n) if executed[i][0] == plan[i]["tool"])
    args_ok = sum(1 for i in range(n)
                  if executed[i][0] == plan[i]["tool"] and args_eq(executed[i][1], plan[i]["args"]))
    step_acc = name_ok / n if n else 0.0
    args_acc = args_ok / n if n else 0.0
    exact_plan = (len(executed) == len(plan)) and all(
        executed[i][0] == plan[i]["tool"] for i in range(len(plan)))
    return step_acc, args_acc, exact_plan


def run_instance(model, tok, inst, tools, max_rounds, max_new, device, temperature=0.0):
    plan = inst["steps"]
    plan_names = [s["tool"] for s in plan]
    st = State()
    executed = []
    results = []
    errors = 0
    do_sample = temperature > 0.0

    msgs = [{"role": "system", "content": SYS_MSG},
            {"role": "user", "content": inst["query"]}]

    for rnd in range(max_rounds):
        prompt = tok.apply_chat_template(msgs, tools=tools, tokenize=False)
        inp = tok(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            gen = model.generate(
                **inp, max_new_tokens=max_new, do_sample=do_sample, temperature=temperature,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        new_ids = gen[0][inp["input_ids"].shape[1]:]
        reply = tok.decode(new_ids, skip_special_tokens=False)
        calls = extract_tool_calls_tolerant(reply)
        if not calls:
            msgs.append({"role": "assistant", "content": reply})
            break
        msgs.append({"role": "assistant", "content": reply})
        for name, args in calls:
            executed.append((name, args))
            out = execute(st, name, args)
            results.append(out)
            if out.startswith("ERROR"):
                errors += 1
            msgs.append({"role": "user", "content": f"<tool_response>{out}</tool_response>"})
        if len(msgs) > 2 * max_rounds + 4:
            break

    step_acc, args_acc, exact_plan = step_metrics(executed, plan)
    ok, checks = verify_instance(st, inst)
    return {
        "id": inst["id"],
        "tag": inst["tag"],
        "verified": bool(ok),
        "checks": checks,
        "step_acc": round(step_acc, 4),
        "args_acc": round(args_acc, 4),
        "exact_plan": bool(exact_plan),
        "exec_errors": errors,
        "calls": len(executed),
        "rounds": rnd + 1,
        "plan_len": len(plan),
        "params": inst["params"],
        "executed": [{"name": n, "args": a} for n, a in executed],
        "plan": plan_names,
        "tool_results": results,
        "final_trace": msgs[-3:],
    }


def summarize(rows, name):
    if not rows:
        return {f"{name}_n": 0}
    return {
        f"{name}_n": len(rows),
        f"{name}_pass": round(sum(r["verified"] for r in rows) / len(rows), 4),
        f"{name}_step_acc": round(sum(r["step_acc"] for r in rows) / len(rows), 4),
        f"{name}_args_acc": round(sum(r["args_acc"] for r in rows) / len(rows), 4),
        f"{name}_exact_plan": round(sum(r["exact_plan"] for r in rows) / len(rows), 4),
        f"{name}_exec_errors": int(sum(r["exec_errors"] for r in rows)),
        f"{name}_avg_calls": round(sum(r["calls"] for r in rows) / len(rows), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
    ap.add_argument("--adapter", default="__none__")
    ap.add_argument("--data", default="/mnt/data/projects/chap11/ma_bench/data/test.jsonl")
    ap.add_argument("--tools", default="/mnt/data/projects/chap11/ma_bench/data/tools_test.json")
    ap.add_argument("--out", default="/mnt/data/projects/chap11/ma_bench/results/base_test.json")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-rounds", type=int, default=24)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data)]
    rows = rows[args.offset:args.offset + args.n]
    tools = json.load(open(args.tools))
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", use_cache=True,
    ).eval()
    if args.adapter and args.adapter != "__none__":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()
    model = model.to(args.device)

    per_tag = {}
    for r in rows:
        per_tag.setdefault(r["tag"], []).append(r)

    res = []
    t0 = time.time()
    for k, inst in enumerate(rows):
        best = None
        for s in range(args.samples):
            r = run_instance(model, tok, inst, tools, args.max_rounds, args.max_new,
                             args.device, args.temperature)
            if best is None or (r["verified"] and not best["verified"]):
                best = r
        r = best
        r["sample"] = args.samples
        res.append(r)
        if (k + 1) % 20 == 0 or k == len(rows) - 1:
            passed = sum(x["verified"] for x in res)
            print(f"[{k+1}/{len(rows)}] pass={passed}/{k+1} "
                  f"({passed*100/(k+1):.1f}%) elapsed={time.time()-t0:.0f}s", flush=True)

    agg = summarize(res, "all")
    web = [r for r in res if r["tag"] in ("web_research", "web_db")]
    novel = [r for r in res if r["tag"] in ("multi_app_plan", "terminal_fix", "calendar_multi", "text_join_flow")]
    trained = [r for r in res if r not in web and r not in novel]
    agg.update(summarize(web, "web_heldout"))
    agg.update(summarize(novel, "novel_combo"))
    agg.update(summarize(trained, "trained_apps"))
    by_tag = {}
    for r in res:
        by_tag[r["tag"]] = summarize([r], r["tag"].replace("_", "-"))
    agg["by_tag"] = by_tag
    agg["n_total"] = len(res)
    agg["adapter"] = args.adapter
    agg["model"] = args.model
    agg["elapsed_s"] = round(time.time() - t0, 1)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": agg, "instances": res}, f, ensure_ascii=False, indent=1)
    print(json.dumps(agg, ensure_ascii=False, indent=1))
    print("MA_EVAL_OK", args.out)


if __name__ == "__main__":
    main()
