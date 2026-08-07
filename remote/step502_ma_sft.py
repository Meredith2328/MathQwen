"""SFT warmup for MultiApp-Agent: teaches the <tool_call>/<tool_response>
loop format on expert multi-app trajectories (train templates only, train tool
schema WITHOUT the held-out `web` app)."""
import argparse
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import datasets
import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

sys_path = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
import sys
sys.path.insert(0, sys_path)
from step500_ma_bench import State, execute

SYS_MSG = ("You are an AI agent. Solve the user's task by calling tools one at a time. "
           "Each tool call must be wrapped as <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>. "
           "After the tool response, continue with the next tool call. "
           "When the task is finished, reply with a short final message and stop.")


def build_messages(row):
    msgs = [{"role": "system", "content": SYS_MSG},
            {"role": "user", "content": row["query"]}]
    st = State()
    for k, step in enumerate(row["steps"]):
        call = json.dumps({"name": step["tool"], "arguments": step["args"]}, ensure_ascii=False)
        msgs.append({"role": "assistant", "content": f"<tool_call>\n{call}\n</tool_call>"})
        out = execute(st, step["tool"], step["args"])
        msgs.append({"role": "user", "content": f"<tool_response>{out}</tool_response>"})
    msgs.append({"role": "assistant", "content": "Task completed."})
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
    ap.add_argument("--data", default="/mnt/data/projects/chap11/ma_bench/data/train.jsonl")
    ap.add_argument("--tools", default="/mnt/data/projects/chap11/ma_bench/data/tools_train.json")
    ap.add_argument("--out", default="/mnt/data/projects/chap11/ma_bench/models/ma_sft")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--exp", default="ma_sft")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data)]
    tools = json.load(open(args.tools))
    ds = []
    max_len = 0
    for r in rows:
        msgs = build_messages(r)
        ds.append({"messages": msgs, "tools": tools})
    ds = datasets.Dataset.from_list(ds)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    sample = tok.apply_chat_template(ds[0]["messages"], tools=ds[0]["tools"], tokenize=True)
    print("SFT sample tokens:", len(sample))
    # report max token length across dataset (approximate via first 40 rows)
    for r in ds.select(range(min(40, len(ds)))):
        t = tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=True)
        max_len = max(max_len, len(t))
    print("SFT approx max tokens (40 rows):", max_len)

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
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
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
    trainer = SFTTrainer(
        model=model, args=cfg, train_dataset=ds,
        processing_class=tok, peft_config=lora,
    )
    trainer.train()
    trainer.save_model(args.out)
    print("MA_SFT_OK", args.out)


if __name__ == "__main__":
    main()
