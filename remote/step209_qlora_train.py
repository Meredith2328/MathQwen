"""QLoRA SFT on Qwen2.5-72B-Instruct (4-bit NF4) with DeepSpeed ZeRO-3 + CPU offload, 2x RTX 5090."""
import argparse
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/home/ubuntu/hf_cache")
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/home/ubuntu/hf_cache/hub/models--unsloth--Qwen2.5-72B-Instruct-bnb-4bit/snapshots/main")
ap.add_argument("--data", default="/mnt/data/projects/chap11/qlora/data/train.jsonl")
ap.add_argument("--out", default="/mnt/data/projects/chap11/qlora/models/qlora_70b_sft")
ap.add_argument("--max-steps", type=int, default=60)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--grad-accum", type=int, default=8)
ap.add_argument("--lora-r", type=int, default=16)
ap.add_argument("--max-seq", type=int, default=512)
ap.add_argument("--exp", default="qlora_70b_sft")
ap.add_argument("--wandb", action="store_true")
args = ap.parse_args()

qcfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.chat_template = tok.chat_template or None

model = AutoModelForCausalLM.from_pretrained(
    args.model,
    trust_remote_code=True,
    quantization_config=qcfg,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map="auto",
    use_cache=False,
)
model.config.use_cache = False
print("HF_DEVICE_MAP:", getattr(model, "hf_device_map", None), flush=True)
print("MEM_GB:", torch.cuda.memory_allocated(0) / 1e9, torch.cuda.memory_allocated(1) / 1e9, flush=True)
if os.environ.get("QLORA_DEBUG_EXIT"):
    print("DEBUG_EXIT after load", flush=True)
    raise SystemExit(0)

lora = LoraConfig(
    r=args.lora_r,
    lora_alpha=args.lora_r * 2,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

ds = load_dataset("json", data_files=args.data, split="train")
run_name = args.exp
ta = SFTConfig(
    output_dir=args.out,
    per_device_train_batch_size=args.batch,
    gradient_accumulation_steps=args.grad_accum,
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_steps=5,
    max_steps=args.max_steps,
    logging_steps=1,
    save_steps=20,
    save_total_limit=1,
    bf16=True,
    gradient_checkpointing=True,
    optim="adamw_torch",
    report_to="wandb" if args.wandb else "none",
    run_name=run_name,
    dataloader_num_workers=2,
    ddp_find_unused_parameters=False,
    max_length=args.max_seq,
    dataset_text_field="messages",
    packing=False,
    completion_only_loss=True,
    loss_type="nll",
)

trainer = SFTTrainer(
    model=model,
    args=ta,
    train_dataset=ds,
    processing_class=tok,
    peft_config=lora,
)

mem0 = torch.cuda.max_memory_allocated() / 1e9
trainer.train()
mem1 = torch.cuda.max_memory_allocated() / 1e9
trainer.save_model(args.out)
tok.save_pretrained(args.out)

info = {
    "exp": args.exp,
    "model": "Qwen2.5-72B-Instruct (bnb-4bit QLoRA)",
    "lora_r": args.lora_r,
    "max_steps": args.max_steps,
    "global_batch": args.batch * args.grad_accum,
    "max_memory_allocated_gb": round(mem1, 2),
    "train_loss_first": float(trainer.state.log_history[0].get("loss", -1)) if trainer.state.log_history else None,
    "train_loss_last": float(trainer.state.log_history[-1].get("loss", -1)) if trainer.state.log_history else None,
}
os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "train_info.json"), "w") as f:
    json.dump(info, f, indent=2)
print("RESULT_JSON:" + json.dumps({"config": {"exp": args.exp, "model": "Qwen2.5-72B-Instruct-bnb-4bit", "lora_r": args.lora_r, "max_steps": args.max_steps, "global_batch": args.batch * args.grad_accum}, "train": info}))
