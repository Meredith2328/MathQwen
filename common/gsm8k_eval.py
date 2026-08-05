"""Unified GSM8K evaluation for all four frameworks.

Usage:
  python gsm8k_eval.py --model <model_dir_or_name> [--adapter <peft_dir>] \
      [--n 500] [--max-new-tokens 512] [--out result.json]
"""

import argparse
import json
import re

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_answer(text: str) -> str | None:
    patterns = [
        r"Final Answer:\s*([^\n]+)",
        r"####\s*([^\n]+)",
        r"答案是?\s*[:：]?\s*([^\n]+)",
        r"Therefore,?\s*(?:the answer is)?\s*([^\n]+)",
    ]
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    lines = text.strip().split("\n")
    for line in reversed(lines):
        nums = re.findall(r"-?\d+\.?\d*", line)
        if nums:
            return nums[-1]
    return None


def normalize_answer(ans: str | None) -> float | None:
    if not ans:
        return None
    ans = ans.strip().replace(",", "").replace("$", "").replace("%", "")
    nums = re.findall(r"-?\d+\.?\d*", ans)
    if not nums:
        return None
    try:
        return float(nums[0])
    except ValueError:
        return None


def is_correct(pred: str, truth: str, tol: float = 1e-4) -> bool:
    p, t = normalize_answer(pred), normalize_answer(truth)
    if p is None or t is None:
        return (pred or "").strip().lower() == (truth or "").strip().lower()
    return abs(p - t) < tol


def build_prompt(question: str) -> str:
    return (
        "<|im_start|>user\n"
        "Solve the following math problem step by step. "
        "Put the final numeric answer on the last line starting with 'Final Answer:'.\n\n"
        f"Question: {question}\n"
        "<|im_end|>\n<|im_start|>assistant\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None, help="tokenizer dir; defaults to --model")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    tok_dir = args.tokenizer or args.model

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    from datasets import load_dataset, load_from_disk
    try:
        ds = load_from_disk("/mnt/data/datasets/gsm8k")["test"]
    except Exception:
        ds = load_dataset("openai/gsm8k", "main", split="test")
    ds = ds.select(range(min(args.n, len(ds))))

    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, dtype=torch.bfloat16
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.to("cuda").eval()

    prompts = [build_prompt(r["question"]) for r in ds]
    questions = [r["question"] for r in ds]
    truths = [r["answer"].split("#### ")[-1] for r in ds]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
    print(f"tokenized {len(prompts)} prompts, max_prompt_tokens={enc['input_ids'].shape[1]}")

    batch_size = 16
    correct = 0
    total_len = 0
    per_sample = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            inputs = {k: v[i:i + batch_size] for k, v in enc.items()}
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            for j, (q, truth) in enumerate(zip(questions[i:i + batch_size], truths[i:i + batch_size])):
                gen = tokenizer.decode(out[j][inputs["input_ids"][j].shape[0]:], skip_special_tokens=True)
                pred = extract_answer(gen)
                ok = bool(pred and is_correct(pred, truth))
                correct += int(ok)
                total_len += len(gen.split())
                per_sample.append({"question": q, "truth": truth, "pred": pred, "correct": ok})
            done = min(i + batch_size, len(prompts))
            if done % 100 == 0 or done == len(prompts):
                print(f"evaluated {done}/{len(ds)} acc={correct / done:.3f} elapsed={time.time() - t0:.1f}s", flush=True)

    res = {
        "accuracy": correct / len(ds),
        "avg_reward": correct / len(ds),
        "avg_response_length": total_len / len(ds),
        "num_samples": len(ds),
        "per_sample": per_sample,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "per_sample"}, indent=2))


if __name__ == "__main__":
    main()
