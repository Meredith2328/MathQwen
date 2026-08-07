import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

t0 = time.time()
tok = AutoTokenizer.from_pretrained("/mnt/data/models/Qwen3-0.6B", trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(
    "/mnt/data/models/Qwen3-0.6B", trust_remote_code=True,
    dtype=torch.bfloat16, attn_implementation="sdpa",
).to("cuda:0").eval()
m = PeftModel.from_pretrained(m, "/mnt/data/projects/chap11/agent_math/models/agent_math_grpo")
print("load", round(time.time() - t0, 1), "s")
p = tok.apply_chat_template(
    [{"role": "user", "content": "Compute 12345 * 6789 using the calculator. What is the result?"}],
    tokenize=False, add_generation_prompt=True,
)
tok.padding_side = "left"
inp = tok([p], return_tensors="pt").to("cuda:0")
t1 = time.time()
out = m.generate(**inp, max_new_tokens=320, do_sample=False, pad_token_id=tok.pad_token_id)
print("gen", round(time.time() - t1, 1), "s for", out.shape[1] - inp["input_ids"].shape[1], "tokens")
print(tok.decode(out[0][inp["input_ids"][0].shape[0]:], skip_special_tokens=False)[:600])
