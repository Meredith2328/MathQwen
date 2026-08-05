"""Smoke test: bitsandbytes 4-bit on sm_120 with Qwen3-0.6B."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "/mnt/data/models/Qwen3-0.6B"
qcfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id, trust_remote_code=True, quantization_config=qcfg, device_map="auto"
)
print("4bit loaded. dtype:", model.dtype, "mem:", torch.cuda.memory_allocated() / 1e9, "GB")
inp = tok(["1+1=", "The capital of France is"], return_tensors="pt", padding=True).to("cuda")
with torch.no_grad():
    out = model.generate(**inp, max_new_tokens=8)
print("gen ok:", tok.batch_decode(out, skip_special_tokens=True))
print("BNB SMOKE OK")
