"""TRL GRPOTrainer + Accelerate + DeepSpeed experiment script.

Usage:
  accelerate launch --config_file ds_zero2.yaml --num_processes 2 train_grpo.py \
      --exp canonical --num-generations 8 --beta 0.001 --lr 1e-6 --lora-r 16 \
      --reward accuracy --max-samples 500 --epochs 3 --batch-size 64
"""

import argparse
import json
import os
import re
import time

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer


def extract_answer(text: str):
    for p in [r"Final Answer:\s*([^\n]+)", r"####\s*([^\n]+)", r"答案是?\s*[:：]?\s*([^\n]+)",
              r"Therefore,?\s*(?:the answer is)?\s*([^\n]+)"]:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    lines = text.strip().split("\n")
    for line in reversed(lines):
        nums = re.findall(r"-?\d+\.?\d*", line)
        if nums:
            return nums[-1]
    return None


def normalize(ans):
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


def accuracy_reward(completions, **kwargs):
    truths = kwargs.get("ground_truth", [])
    rewards = []
    for c, t in zip(completions, truths):
        p, t2 = normalize(extract_answer(c)), normalize(t)
        ok = False
        if p is not None and t2 is not None:
            ok = abs(p - t2) < 1e-4
        else:
            ok = (extract_answer(c) or "").strip().lower() == (t or "").strip().lower()
        rewards.append(1.0 if ok else 0.0)
    return rewards


def length_penalty_reward(completions, **kwargs):
    base = accuracy_reward(completions, **kwargs)
    out = []
    for r, c in zip(base, completions):
        penalty = 0.1 * min(1.0, len(c) / 1024)
        out.append(max(0.0, r - penalty))
    return out


def format_reward(completions, **kwargs):
    base = accuracy_reward(completions, **kwargs)
    out = []
    for r, c in zip(base, completions):
        has_final = "Final Answer:" in c
        out.append(r + (0.25 if has_final else -0.25))
    return out


REWARDS = {
    "accuracy": accuracy_reward,
    "length_penalty": length_penalty_reward,
    "format": format_reward,
}


def build_prompt(q: str) -> str:
    return (
        "<|im_start|>user\n"
        "Solve the following math problem step by step. "
        "Put the final numeric answer on the last line starting with 'Final Answer:'.\n\n"
        f"Question: {q}\n"
        "<|im_end|>\n<|im_start|>assistant\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="canonical")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--output-dir", default="/mnt/data/projects/chap11/deepspeed/models")
    ap.add_argument("--max-samples", type=int, default=500)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=64)  # prompts per device per step
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.001)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--reward", choices=list(REWARDS), default="accuracy")
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--grad-checkpoint", action="store_true", default=True)
    ap.add_argument("--torch-compile", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    # ---- data ----
    ds = load_dataset("openai/gsm8k", "main", split="train")
    ds = ds.select(range(min(args.max_samples, len(ds))))

    def fmt(row):
        return {
            "prompt": build_prompt(row["question"]),
            "ground_truth": row["answer"].split("#### ")[-1],
        }

    ds = ds.map(fmt, remove_columns=ds.column_names)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- model + lora ----
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=torch.bfloat16 if args.bf16 else torch.float16
    )
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    report_to = ["wandb", "tensorboard"] if os.environ.get("WANDB_API_KEY") else ["tensorboard"]
    train_args = GRPOConfig(
        output_dir=os.path.join(args.output_dir, args.exp),
        run_name=args.exp,
        num_train_epochs=args.epochs if args.max_steps <= 0 else 0.0,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        beta=args.beta,
        learning_rate=args.lr,
        warmup_steps=0,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.grad_checkpoint,
        torch_compile=args.torch_compile,
        logging_steps=1,
        save_strategy="steps",
        save_steps=1000,
        report_to=report_to,
        seed=args.seed,
        remove_unused_columns=False,
        log_completions=False,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        args=train_args,
        train_dataset=ds,
        reward_funcs=REWARDS[args.reward],
        peft_config=peft_config,
    )

    t0 = time.time()
    trainer.train()
    wall = time.time() - t0

    trainer.save_model(os.path.join(args.output_dir, args.exp))
    tokenizer.save_pretrained(os.path.join(args.output_dir, args.exp))

    summary = {
        "exp": args.exp,
        "wall_time_s": round(wall, 2),
        "config": vars(args),
    }
    print("RESULT_JSON:" + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
