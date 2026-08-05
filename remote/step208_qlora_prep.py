"""Prepare a small GSM8K chat JSONL for the 70B QLoRA SFT (parameter-scaling demo)."""
import json
import os

from datasets import load_from_disk, load_dataset

OUT = "/mnt/data/projects/chap11/qlora/data"
os.makedirs(OUT, exist_ok=True)

try:
    ds = load_from_disk("/mnt/data/datasets/gsm8k")["train"]
except Exception:
    ds = load_dataset("openai/gsm8k", "main", split="train")

N_TRAIN = int(os.environ.get("QLORA_N", "300"))
rows = []
for r in ds.select(range(N_TRAIN)):
    question = r["question"]
    answer = r["answer"].split("#### ")[-1]
    msgs = [
        {"role": "user", "content": (
            "Solve the following math problem step by step. "
            "Put the final numeric answer on the last line starting with 'Final Answer:'.\n\n"
            f"Question: {question}"
        )},
        {"role": "assistant", "content": f"Final Answer: {answer}"},
    ]
    rows.append({"messages": msgs})

with open(os.path.join(OUT, "train.jsonl"), "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {len(rows)} samples -> {OUT}/train.jsonl")
