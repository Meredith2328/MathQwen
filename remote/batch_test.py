import json
import math
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression.

    Args:
        expression: The arithmetic expression to evaluate, e.g. "123*456".
    """
    return str(eval(expression, {"__builtins__": {}}, math.__dict__))


tok = AutoTokenizer.from_pretrained("/mnt/data/models/Qwen3-0.6B", trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    "/mnt/data/models/Qwen3-0.6B", trust_remote_code=True,
    dtype=torch.bfloat16, attn_implementation="sdpa",
).to("cuda:0").eval()

rows = [json.loads(l) for l in open("/mnt/data/projects/chap11/agent_math/data/test.jsonl")][:4]
prompts = [
    tok.apply_chat_template(
        [{"role": "user", "content": r["query"] + "\nUse the calculator tool."}],
        tools=[calculator], tokenize=False, add_generation_prompt=True,
    )
    for r in rows
]

# single
for i, p in enumerate(prompts):
    inp = tok([p], return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=320, do_sample=False, pad_token_id=tok.pad_token_id)
    gen = tok.decode(out[0][inp["input_ids"][0].shape[0]:], skip_special_tokens=False)
    print(f"[single {i}] len={len(gen)} {gen[:500]}".replace("\n", " "))
    print(f"[single {i} tail] {gen[-200:]}".replace("\n", " "))

# batch
inp = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
with torch.no_grad():
    out = model.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
for i in range(len(prompts)):
    plen = inp["input_ids"][i].shape[0]
    gen = tok.decode(out[i][plen:], skip_special_tokens=False)
    print(f"[batch {i}] len={len(gen)} {gen[:500]}".replace("\n", " "))
    print(f"[batch {i} tail] {gen[-200:]}".replace("\n", " "))
