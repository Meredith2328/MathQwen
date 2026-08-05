"""Quick 4-bit load test for Qwen2.5-72B on 1 GPU."""
import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

os.environ["HF_HOME"] = "/home/ubuntu/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
model_id = "/home/ubuntu/hf_cache/hub/models--unsloth--Qwen2.5-72B-Instruct-bnb-4bit/snapshots/main"

qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                          bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    model_id, trust_remote_code=True, quantization_config=qcfg,
    dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto",
)
print(f"loaded in {time.time()-t0:.0f}s, mem0={torch.cuda.memory_allocated(0)/1e9:.1f}GB mem1={torch.cuda.memory_allocated(1)/1e9:.1f}GB")
inp = tok(["1+1="], return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model.generate(**inp, max_new_tokens=8)
print("gen:", tok.decode(out[0], skip_special_tokens=True))
print("LOADTEST OK")
