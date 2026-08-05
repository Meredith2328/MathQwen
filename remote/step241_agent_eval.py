"""Evaluate function-calling accuracy: parse the model's JSON tool call, check name+args."""
import argparse
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_tool_call(text):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return d.get("name"), d.get("arguments")
    except Exception:
        return None


def norm(s):
    return str(s).strip().lower().replace(" ", "")


ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", default="/mnt/data/projects/chap11/agent/data/test.jsonl")
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--max-new-tokens", type=int, default=120)
ap.add_argument("--out", default=None)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    args.model, trust_remote_code=True, dtype=torch.bfloat16,
    attn_implementation="sdpa", device_map="auto",
).eval()

rows = [json.loads(l) for l in open(args.data)][: args.n]
PROMPT_TMPL = (
    "You are a helpful assistant that can call tools. Available tools:\n{tools}\n"
    "User request: {query}\n"
    'Output ONLY a single JSON tool call in this exact format: {{"name": "<tool_name>", "arguments": {{...}}}}'
)
prompts = [PROMPT_TMPL.format(tools=r["tools"], query=r["query"]) for r in rows]
enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")

name_ok = arg_ok = full_ok = fmt_ok = 0
per = []
with torch.no_grad():
    for i in range(0, len(rows), 16):
        inp = {k: v[i:i + 16] for k, v in enc.items()}
        out = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        for j, r in enumerate(rows[i:i + 16]):
            gen = tok.decode(out[j][inp["input_ids"][j].shape[0]:], skip_special_tokens=True)
            parsed = parse_tool_call(gen)
            no = ao = fo = False
            if parsed is not None:
                fmt_ok += 1
                fo = True
                name, argsd = parsed
                no = norm(name) == norm(r["tool"])
                exp = r["args"]
                ao = bool(argsd) and all(norm(argsd.get(k)) == norm(v) for k, v in exp.items())
                if no and ao:
                    full_ok += 1
            name_ok += int(no)
            arg_ok += int(ao)
            per.append({"query": r["query"], "tool": r["tool"], "args": r["args"],
                        "gen": gen[:200], "name_ok": no, "arg_ok": ao, "fmt_ok": fo})
            print(f"{i + j + 1}/{len(rows)} name={name_ok / (i + j + 1):.3f} full={full_ok / (i + j + 1):.3f}", flush=True)

n = len(rows)
res = {
    "num_samples": n,
    "format_accuracy": fmt_ok / n,
    "tool_name_accuracy": name_ok / n,
    "args_accuracy": arg_ok / n,
    "full_accuracy": full_ok / n,
    "per_sample": per,
}
if args.out:
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "per_sample"}, indent=2))
