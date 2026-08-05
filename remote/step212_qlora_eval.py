"""Unified GSM8K eval for 4-bit QLoRA models (base repo + LoRA adapter)."""
import argparse
import json
import os
import re
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/home/ubuntu/hf_cache")
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def extract_answer(text: str):
    for p in [r"Final Answer:\s*([^\n]+)", r"####\s*([^\n]+)", r"Therefore,?\s*(?:the answer is)?\s*([^\n]+)"]:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    for line in reversed(text.strip().split("\n")):
        nums = re.findall(r"-?\d+\.?\d*", line)
        if nums:
            return nums[-1]
    return None


def is_correct(pred, truth, tol=1e-4):
    def norm(a):
        if not a:
            return None
        a = a.strip().replace(",", "").replace("$", "").replace("%", "")
        nums = re.findall(r"-?\d+\.?\d*", a)
        try:
            return float(nums[0]) if nums else None
        except ValueError:
            return None
    p, t = norm(pred), norm(truth)
    if p is None or t is None:
        return (pred or "").strip().lower() == (truth or "").strip().lower()
    return abs(p - t) < tol


ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--adapter", default=None)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--max-new-tokens", type=int, default=512)
ap.add_argument("--out", default=None)
args = ap.parse_args()

qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"

from datasets import load_from_disk, load_dataset
try:
    ds = load_from_disk("/mnt/data/datasets/gsm8k")["test"]
except Exception:
    ds = load_dataset("openai/gsm8k", "main", split="test")
ds = ds.select(range(min(args.n, len(ds))))

model = AutoModelForCausalLM.from_pretrained(
    args.model, trust_remote_code=True, quantization_config=qcfg,
    dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto",
)
if args.adapter:
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload() if False else model
model.eval()

def build_prompt(q):
    return ("<|im_start|>user\nSolve the following math problem step by step. "
            "Put the final numeric answer on the last line starting with 'Final Answer:'.\n\n"
            f"Question: {q}\n<|im_end|>\n<|im_start|>assistant\n")

prompts = [build_prompt(r["question"]) for r in ds]
truths = [r["answer"].split("#### ")[-1] for r in ds]
enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
correct, total_len, per = 0, 0, []
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(prompts), 4):
        inp = {k: v[i:i + 4] for k, v in enc.items()}
        out = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        for j, truth in enumerate(truths[i:i + 4]):
            gen = tok.decode(out[j][inp["input_ids"][j].shape[0]:], skip_special_tokens=True)
            pred = extract_answer(gen)
            ok = bool(pred and is_correct(pred, truth))
            correct += int(ok)
            total_len += len(gen.split())
            per.append({"question": ds[i + j]["question"], "truth": truth, "pred": pred, "correct": ok})
        print(f"{min(i + 4, len(prompts))}/{len(prompts)} acc={correct / min(i + 4, len(prompts)):.3f}", flush=True)

res = {"accuracy": correct / len(ds), "avg_reward": correct / len(ds),
       "avg_response_length": total_len / len(ds), "num_samples": len(ds), "per_sample": per}
if args.out:
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "per_sample"}, indent=2))
