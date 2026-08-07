"""SFT warmup: teach Qwen3-0.6B the exact function-calling JSON format, then GRPO polishes."""
import argparse
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
ap.add_argument("--data", default="/mnt/data/projects/chap11/agent/data/train.jsonl")
ap.add_argument("--out", default="/mnt/data/projects/chap11/agent/models/agent_sft")
ap.add_argument("--epochs", type=float, default=3.0)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--max-length", type=int, default=256)
ap.add_argument("--exp", default="agent_sft")
ap.add_argument("--wandb", action="store_true")
args = ap.parse_args()

PROMPT_TMPL = (
    "You are a helpful assistant that can call tools. Available tools:\n{tools}\n"
    "User request: {query}\n"
    'Output ONLY a single JSON tool call in this exact format: {{"name": "<tool_name>", "arguments": {{...}}}}'
)

ds = load_dataset("json", data_files=args.data, split="train")


def fmt(row):
    return {
        "messages": [
            {"role": "user", "content": PROMPT_TMPL.format(tools=row["tools"], query=row["query"])},
            {"role": "assistant", "content": row["answer"]},
        ]
    }


ds = ds.map(fmt).remove_columns([c for c in ds.column_names if c != "messages"])

tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    args.model, trust_remote_code=True, dtype=torch.bfloat16,
    attn_implementation="sdpa", use_cache=False,
)
lora = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
)
cfg = SFTConfig(
    output_dir=args.out,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=args.lr,
    num_train_epochs=args.epochs,
    logging_steps=1,
    save_strategy="no",
    bf16=True,
    gradient_checkpointing=True,
    optim="adamw_torch",
    report_to="wandb" if args.wandb else "none",
    run_name=args.exp,
    max_length=args.max_length,
    dataset_text_field="messages",
    packing=False,
    completion_only_loss=True,
    loss_type="nll",
)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds,
                     processing_class=tok, peft_config=lora)
trainer.train()
trainer.save_model(args.out)
print("AGENT_SFT_OK")
