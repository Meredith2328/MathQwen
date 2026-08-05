import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/home/ubuntu/hf_cache")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = "/home/ubuntu/hf_cache/hub/models--unsloth--Qwen2.5-72B-Instruct-bnb-4bit/snapshots/main"
qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                          bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
print("tokenizer ok")
model = AutoModelForCausalLM.from_pretrained(
    model_id, trust_remote_code=True, quantization_config=qcfg,
    dtype=torch.bfloat16, attn_implementation="sdpa",
    device_map="auto", use_cache=False,
)
print("hf_device_map:", model.hf_device_map)
print("mem:", torch.cuda.memory_allocated(0)/1e9, torch.cuda.memory_allocated(1)/1e9)
print("OK")
