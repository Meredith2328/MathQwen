"""Manual multi-turn tool loop test: does Qwen3-0.6B call the calculator and solve?"""
import json
import re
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
    import math
    return str(eval(expression, {"__builtins__": {}}, math.__dict__))


def extract_tool_call(text):
    # Qwen3 tool call format: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
        return d.get("name"), d.get("arguments", {})
    except Exception:
        return None


def run_agent(query, max_rounds=3, max_new=320):
    msgs = [{"role": "user", "content": query + "\nUse the calculator tool."}]
    for rnd in range(max_rounds):
        prompt = tok.apply_chat_template(msgs, tools=[calculator], tokenize=False, add_generation_prompt=True)
        inp = tok([prompt], return_tensors="pt").to("cuda")
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0][inp["input_ids"][0].shape[0]:], skip_special_tokens=False)
        print(f"--- round {rnd} gen ---")
        print(gen.replace("\n", " | ")[:500])
        call = extract_tool_call(gen)
        if call is None:
            return gen
        name, args = call
        if name == "calculator":
            result = calculator(args.get("expression", ""))
            msgs.append({"role": "assistant", "content": gen.split("</tool_call>")[0] + "</tool_call>"})
            msgs.append({"role": "tool", "content": result, "tool_call_id": "call_1"})
            print(">>> tool result:", result)
        else:
            return gen
    return gen


q = "Using the calculator, compute 23456 * 7890 + 12345. What is the result?"
print("ANSWER EXPECTED:", eval("23456 * 7890 + 12345"))
run_agent(q)
