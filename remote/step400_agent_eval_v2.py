"""Faster batched multi-turn calculator-agent eval + single-shot tool-call eval.

Usage:
  python step400_agent_eval_v2.py --task calc --adapter <dir|None> --data test.jsonl \
      --n 100 --max-new 320 --max-rounds 3 --out grpo_eval.json
  python step400_agent_eval_v2.py --task toolcall --adapter <dir|None> --data agent_test.jsonl ...
"""
import argparse
import json
import math
import re
import time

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
    parts = re.split(r"<tool_response>.*?</tool_response>", text, flags=re.DOTALL)
    tail = parts[-1]
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", tail)
    if nums:
        return nums[-1].replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "") if nums else None


def to_num(s):
    """Extract the first number from a tool output string like '2280.00 EUR'."""
    m = re.search(r"[-+]?\d[\d,]*\.?\d*", str(s))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except Exception:
        return None


def parse_tool_call_json(text):
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
            if isinstance(obj, dict):
                return obj.get("name"), obj.get("arguments")
        except Exception:
            continue
    return None


def norm(s):
    return str(s).strip().lower().replace(" ", "")


def make_12_tools():
    """Return the 12 Hello-Agents-style tools as Python functions for the Qwen3 template."""
    def calculator(expression: str) -> str:
        """Evaluate a basic arithmetic expression.

        Args:
            expression: The arithmetic expression to evaluate, e.g. "123*456".
        """
        return str(eval(expression, {"__builtins__": {}}, math.__dict__))

    def weather(city: str) -> str:
        """Get current weather for a city.

        Args:
            city: Name of the city.
        """
        return f"weather in {city}: sunny, 22C"

    def datetime(timezone: str) -> str:
        """Get current date and time.

        Args:
            timezone: IANA timezone string.
        """
        return "2026-08-06 10:00:00"

    def unit_converter(value: str, from_unit: str, to_unit: str) -> str:
        """Convert a value between units.

        Args:
            value: Numeric value to convert.
            from_unit: Source unit.
            to_unit: Target unit.
        """
        return "converted"

    def currency_converter(amount: str, from_currency: str, to_currency: str) -> str:
        """Convert an amount between currencies.

        Args:
            amount: Amount to convert.
            from_currency: Source currency code.
            to_currency: Target currency code.
        """
        return "converted"

    def web_search(query: str) -> str:
        """Search the web.

        Args:
            query: Search query.
        """
        return "search results"

    def wikipedia(query: str) -> str:
        """Look up a topic on Wikipedia.

        Args:
            query: Article title or topic.
        """
        return "wikipedia summary"

    def email_sender(to: str, subject: str, body: str) -> str:
        """Send an email.

        Args:
            to: Recipient address.
            subject: Email subject.
            body: Email body.
        """
        return "sent"

    def alarm(time: str) -> str:
        """Set an alarm.

        Args:
            time: Alarm time.
        """
        return "alarm set"

    def reminder(text: str, time: str) -> str:
        """Create a reminder.

        Args:
            text: Reminder text.
            time: Reminder time.
        """
        return "reminder set"

    def calendar(title: str, time: str) -> str:
        """Create a calendar event.

        Args:
            title: Event title.
            time: Event time.
        """
        return "event created"

    def translate(text: str, target_language: str) -> str:
        """Translate text.

        Args:
            text: Text to translate.
            target_language: Target language.
        """
        return "translated"

    return [calculator, weather, datetime, unit_converter, currency_converter,
            web_search, wikipedia, email_sender, alarm, reminder, calendar, translate]


def make_multitool_tools():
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

    return [calculator, currency_converter, unit_converter]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["calc", "toolcall", "toolcall2", "multitool"], default="calc")
    ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default="/mnt/data/projects/chap11/agent_math/data/test.jsonl")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--length-hint", action="store_true",
                    help="Append an explicit step-count hint to the user message")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.adapter or args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda:0").eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
    print(f"[load {time.time()-t0:.1f}s]", flush=True)

    rows = [json.loads(l) for l in open(args.data)][: args.n]

    if args.task == "toolcall":
        run_toolcall(args, tok, model, rows)
        return
    if args.task == "toolcall2":
        run_toolcall2(args, tok, model, rows)
        return
    if args.task == "multitool":
        run_multitool(args, tok, model, rows)
        return
    run_calc(args, tok, model, rows)


def run_toolcall2(args, tok, model, rows):
    tools = make_12_tools()
    per = []
    B = args.batch
    for s in range(0, len(rows), B):
        chunk = rows[s:s + B]
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": r["query"]}],
                tools=tools, tokenize=False, add_generation_prompt=True,
            )
            for r in chunk
        ]
        inp = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
        with torch.no_grad():
            out = model.generate(
                **inp, max_new_tokens=args.max_new, do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        for i, r in enumerate(chunk):
            gen = tok.decode(out[i][inp["input_ids"][i].shape[0]:], skip_special_tokens=False)
            call = extract_tool_call(gen)
            fmt_ok = call is not None
            name_ok = False
            args_ok = False
            if call is not None:
                name, argd = call
                name_ok = norm(name) == norm(r["tool"])
                if name_ok:
                    exp_args = r.get("args", {})
                    if isinstance(exp_args, dict) and isinstance(argd, dict):
                        args_ok = all(norm(argd.get(k)) == norm(v) for k, v in exp_args.items())
            per.append({
                "query": r["query"], "expected": r.get("tool"), "expected_args": r.get("args"),
                "gen": gen[:400], "format_ok": fmt_ok, "name_ok": name_ok, "args_ok": args_ok,
            })
        n_done = s + len(chunk)
        print(f"[{n_done}/{len(rows)}] " + fmt_agg(aggregate(per, "toolcall")), flush=True)
    save(args, rows, per, "toolcall")


def run_multitool(args, tok, model, rows):
    tools = make_multitool_tools()
    tool_map = {t.__name__: t for t in tools}
    B = args.batch
    states = []
    for r in rows:
        states.append({
            "query": r["query"],
            "answer": r["answer"],
            "steps": r.get("steps"),
            "msgs": [{"role": "user", "content": r["query"] + "\nUse the tools to work step by step."}],
            "calls": [], "gen": "", "done": False, "turns": 0,
        })

    for rnd in range(args.max_rounds):
        active = [st for st in states if not st["done"]]
        if not active:
            break
        for s in range(0, len(active), B):
            chunk = active[s:s + B]
            prompts = [
                tok.apply_chat_template(st["msgs"], tools=tools, tokenize=False, add_generation_prompt=True)
                for st in chunk
            ]
            inp = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
            with torch.no_grad():
                out = model.generate(
                    **inp, max_new_tokens=args.max_new, do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            for i, st in enumerate(chunk):
                st["turns"] += 1
                gen = tok.decode(out[i][inp["input_ids"][i].shape[0]:], skip_special_tokens=False)
                call = extract_tool_call(gen)
                if call is None:
                    st["done"] = True
                    st["gen"] = gen
                    continue
                name, argd = call
                st["calls"].append((name, argd))
                if name in tool_map and isinstance(argd, dict):
                    try:
                        result = str(tool_map[name](**argd))
                    except Exception:
                        result = "ERROR"
                    clean = gen.split("</tool_call>")[0] + "</tool_call>"
                    st["msgs"].append({"role": "assistant", "content": clean})
                    st["msgs"].append({"role": "tool", "content": result, "tool_call_id": "call_1"})
                else:
                    st["done"] = True
                    st["gen"] = gen
        if rnd == args.max_rounds - 1:
            for st in states:
                st["done"] = True
        n_done = sum(st["done"] for st in states)
        n_calls = sum(len(st["calls"]) for st in states)
        print(f"[round {rnd+1}/{args.max_rounds} done] finished={n_done}/{len(states)} calls={n_calls}", flush=True)

    per = []
    for st in states:
        expected = float(st["answer"])
        expected_vals = [s.get("value") for s in (st.get("steps") or [])]
        correct_steps = set()
        for st_step in (st.get("steps") or []):
            exp_val = str(st_step.get("value"))
            for name, argd in st["calls"]:
                if not isinstance(argd, dict):
                    continue
                fn = tool_map.get(st_step["tool"])
                if fn is None:
                    continue
                try:
                    out = str(fn(**argd))
                    out_num = to_num(out)
                    exp_num = to_num(exp_val)
                    if out_num is not None and exp_num is not None and abs(out_num - exp_num) < 0.01:
                        correct_steps.add(exp_val)
                except Exception:
                    continue
        has_tool = len(st["calls"]) > 0
        ans = extract_final_answer(st["gen"])
        ans_ok = False
        if ans is not None:
            try:
                ans_ok = abs(float(ans) - expected) < 0.01
            except Exception:
                pass
        n_steps = len(expected_vals)
        per.append({
            "query": st["query"], "expected": st["answer"], "tool_called": has_tool,
            "final_ok": ans_ok, "solved": ans_ok,
            "gen": st["gen"][:600], "calls": st["calls"],
            "step_accuracy": len(correct_steps) / n_steps if n_steps else None,
            "all_steps_ok": n_steps > 0 and len(correct_steps) == n_steps,
        })
    save(args, rows, per, "calc")


def run_toolcall(args, tok, model, rows):
    PROMPT_TMPL = (
        "You are a helpful assistant that can call tools. Available tools:\n{tools}\n"
        "User request: {query}\n"
        'Output ONLY a single JSON tool call in this exact format: {{"name": "<tool_name>", "arguments": {{...}}}}'
    )
    per = []
    B = args.batch
    for s in range(0, len(rows), B):
        chunk = rows[s:s + B]
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": PROMPT_TMPL.format(tools=r["tools"], query=r["query"])}],
                tokenize=False, add_generation_prompt=True,
            )
            for r in chunk
        ]
        inp = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
        with torch.no_grad():
            out = model.generate(
                **inp, max_new_tokens=args.max_new, do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        for i, r in enumerate(chunk):
            gen = tok.decode(out[i][inp["input_ids"][i].shape[0]:], skip_special_tokens=False)
            call = parse_tool_call_json(gen)
            fmt_ok = call is not None
            name_ok = False
            args_ok = False
            if call is not None:
                name, argd = call
                name_ok = norm(name) == norm(r["tool"])
                if name_ok:
                    exp_args = r.get("args", {})
                    if isinstance(exp_args, dict) and isinstance(argd, dict):
                        args_ok = all(norm(argd.get(k)) == norm(v) for k, v in exp_args.items())
            per.append({
                "query": r["query"], "expected": r.get("tool"), "expected_args": r.get("args"),
                "gen": gen[:400], "format_ok": fmt_ok, "name_ok": name_ok, "args_ok": args_ok,
            })
        n_done = s + len(chunk)
        agg = aggregate(per, "toolcall")
        print(f"[{n_done}/{len(rows)}] " + fmt_agg(agg), flush=True)
    save(args, rows, per, "toolcall")


def run_calc(args, tok, model, rows):
    B = args.batch
    states = []  # each: dict(query, answer, msgs, calls, gen, done)
    for r in rows:
        user_content = r["query"] + "\nUse the calculator tool."
        if args.length_hint and r.get("steps"):
            n = len(r["steps"])
            user_content += f"\nThis problem has exactly {n} calculation steps. Call the calculator tool once per step."
        states.append({
            "query": r["query"],
            "answer": r["answer"],
            "steps": r.get("steps"),
            "kind": r.get("kind"),
            "length": r.get("length"),
            "msgs": [{"role": "user", "content": user_content}],
            "calls": [], "gen": "", "done": False, "turns": 0,
        })

    per = []
    for rnd in range(args.max_rounds):
        active = [st for st in states if not st["done"]]
        if not active:
            break
        for s in range(0, len(active), B):
            chunk = active[s:s + B]
            prompts = [
                tok.apply_chat_template(st["msgs"], tools=[calculator], tokenize=False, add_generation_prompt=True)
                for st in chunk
            ]
            inp = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
            with torch.no_grad():
                out = model.generate(
                    **inp, max_new_tokens=args.max_new, do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            for i, st in enumerate(chunk):
                st["turns"] += 1
                gen = tok.decode(out[i][inp["input_ids"][i].shape[0]:], skip_special_tokens=False)
                call = extract_tool_call(gen)
                if call is None:
                    st["done"] = True
                    st["gen"] = gen
                    continue
                name, argd = call
                st["calls"].append((name, argd))
                if name == "calculator" and isinstance(argd, dict) and argd.get("expression"):
                    try:
                        result = calculator(argd["expression"])
                    except Exception:
                        result = "ERROR"
                    clean = gen.split("</tool_call>")[0] + "</tool_call>"
                    st["msgs"].append({"role": "assistant", "content": clean})
                    st["msgs"].append({"role": "tool", "content": result, "tool_call_id": "call_1"})
                else:
                    st["done"] = True
                    st["gen"] = gen
        # samples that made a tool call in the last allowed round are finished
        if rnd == args.max_rounds - 1:
            for st in states:
                st["done"] = True
        n_done = sum(st["done"] for st in states)
        n_calls = sum(len(st["calls"]) for st in states)
        print(f"[round {rnd+1}/{args.max_rounds} done] finished={n_done}/{len(states)} calls={n_calls}", flush=True)

    for st in states:
        expected = float(st["answer"])
        has_tool = any(name == "calculator" for name, _ in st["calls"])
        expr_ok = False
        correct_steps = set()
        expected_vals = [s.get("value") for s in (st.get("steps") or [])]
        for name, argd in st["calls"]:
            if name == "calculator" and isinstance(argd, dict):
                try:
                    val = float(calculator(argd.get("expression", "")))
                    if abs(val - expected) < 1e-4:
                        expr_ok = True
                    for ev in expected_vals:
                        if ev is not None:
                            try:
                                if abs(val - float(ev)) < 1e-4:
                                    correct_steps.add(ev)
                            except Exception:
                                pass
                except Exception:
                    pass
        ans = extract_final_answer(st["gen"])
        ans_ok = False
        if ans is not None:
            try:
                ans_ok = abs(float(ans) - expected) < 1e-4
            except Exception:
                pass
        n_steps = len(expected_vals)
        per.append({
            "query": st["query"], "expected": st["answer"], "tool_called": has_tool,
            "expr_ok": expr_ok, "final_ok": ans_ok,
            "solved": expr_ok and ans_ok, "gen": st["gen"][:600], "calls": st["calls"],
            "step_accuracy": len(correct_steps) / n_steps if n_steps else None,
            "all_steps_ok": n_steps > 0 and len(correct_steps) == n_steps,
            "n_steps": n_steps,
            "kind": st.get("kind"),
            "length": st.get("length"),
            "turns": st.get("turns"),
        })
    save(args, rows, per, "calc")


def aggregate(items, task):
    n = len(items)
    if task == "toolcall":
        return {
            "num_samples": n,
            "format_accuracy": sum(i["format_ok"] for i in items) / n,
            "tool_name_accuracy": sum(i["name_ok"] for i in items) / n,
            "args_accuracy": sum(i["args_ok"] for i in items) / n,
            "full_accuracy": sum(i["format_ok"] and i["args_ok"] for i in items) / n,
        }
    return {
        "num_samples": n,
        "tool_call_rate": sum(i["tool_called"] for i in items) / n,
        "final_answer_accuracy": sum(i["final_ok"] for i in items) / n,
        "solved_accuracy": sum(i["solved"] for i in items) / n,
        "step_accuracy": (sum(i["step_accuracy"] or 0 for i in items) / n
                          if any(i["step_accuracy"] is not None for i in items) else None),
        "all_steps_rate": (sum(i["all_steps_ok"] for i in items) / n
                           if any(i["all_steps_ok"] for i in items) else None),
    }


def fmt_agg(agg):
    if "tool_call_rate" in agg:
        extra = ""
        if agg.get("step_accuracy") is not None:
            all_steps = agg.get("all_steps_rate")
            extra = f" step={agg['step_accuracy']:.3f} allsteps={all_steps if all_steps is None else round(all_steps, 3)}"
        return (f"tool={agg['tool_call_rate']:.3f} final={agg['final_answer_accuracy']:.3f} "
                f"solved={agg['solved_accuracy']:.3f}{extra}")
    return (f"fmt={agg['format_accuracy']:.3f} name={agg['tool_name_accuracy']:.3f} "
            f"args={agg['args_accuracy']:.3f} full={agg['full_accuracy']:.3f}")


def save(args, rows, per, task):
    agg = aggregate(per, task)
    res = {"task": task, **agg, "per_sample": per}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
    print("FINAL " + fmt_agg(agg), flush=True)


if __name__ == "__main__":
    main()
