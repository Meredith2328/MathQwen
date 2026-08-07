"""Diagnose: does the model emit a tool call within 512 tokens under sampling (temp 0.9)?"""
import json
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/mnt/data/models/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True,
                                             dtype=torch.bfloat16, attn_implementation="sdpa",
                                             device_map="auto").eval()


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression.

    Args:
        expression: The arithmetic expression to evaluate, e.g. "123*456".
    """
    return str(eval(expression, {"__builtins__": {}}, math.__dict__))


rows = [json.loads(l) for l in open("/mnt/data/projects/chap11/agent_math/data/train.jsonl")][:4]
for r in rows:
    q = r["query"] + "\nUse the calculator tool."
    msgs = [{"role": "user", "content": q}]
    prompt = tok.apply_chat_template(msgs, tools=[calculator], tokenize=False, add_generation_prompt=True)
    inp = tok([prompt], return_tensors="pt").to("cuda")
    out = model.generate(**inp, max_new_tokens=512, do_sample=True, temperature=0.9,
                         pad_token_id=tok.pad_token_id)
    gen = tok.decode(out[0][inp["input_ids"][0].shape[0]:], skip_special_tokens=False)
    print("Q:", q[:60])
    print("has tool_call:", "<tool_call>" in gen, "| len:", len(gen.split()))
    print(gen[:300].replace("\n", " | "))
    print("=" * 40)
