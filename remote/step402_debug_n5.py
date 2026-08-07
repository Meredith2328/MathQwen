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
    model_name = "/mnt/data/models/Qwen3-0.6B"
    adapter = os.environ.get("ADAPTER") or None
    tok = AutoTokenizer.from_pretrained(adapter or model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda:0").eval()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model.eval()

    rows = [json.loads(l) for l in open("/mnt/data/projects/chap11/agent_math/data/test.jsonl")][:5]
    for r in rows:
        msgs = [{"role": "user", "content": r["query"] + "\nUse the calculator tool."}]
        for rnd in range(3):
            prompt = tok.apply_chat_template(msgs, tools=[calculator], tokenize=False, add_generation_prompt=True)
            inp = tok([prompt], return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=320, do_sample=False, pad_token_id=tok.pad_token_id)
            gen = tok.decode(out[0][inp["input_ids"][0].shape[0]:], skip_special_tokens=False)
            call = extract_tool_call(gen)
            print("Q:", r["query"][:70])
            print("R" + str(rnd + 1) + ":", gen[:250].replace("\n", " "))
            if call is None:
                break
            name, argd = call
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
        print("=" * 60)


if __name__ == "__main__":
    main()
