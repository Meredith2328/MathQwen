"""SFT warmup on expert multi-step calculator trajectories (teaches the tool-loop format)."""
import argparse
import json
import math
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import datasets
import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression.

    Args:
        expression: The arithmetic expression to evaluate, e.g. "123*456".
    """
    return str(eval(expression, {"__builtins__": {}}, math.__dict__))


def tool_schema():
    from transformers.utils.chat_template_utils import get_json_schema
    return get_json_schema(calculator)


def to_messages(row):
    """Build conversational messages for a (possibly multi-step) calculator row."""
    msgs = [{"role": "user", "content": row["query"] + "\nUse the calculator tool."}]
    steps = row.get("steps") or [{"expression": row.get("expr", ""), "value": row["answer"]}]
    for i, st in enumerate(steps):
        think = f"Step {i+1}: compute {st['expression']}."
        msgs.append({
            "role": "assistant",
            "content": f"<think>\n{think}\n</think>\n"
                       f'<tool_call>\n{{"name": "calculator", "arguments": {{"expression": "{st["expression"]}"}}}}\n</tool_call>',
        })
        msgs.append({"role": "user", "content": f"<tool_response>{st['value']}</tool_response>"})
    msgs.append({"role": "assistant", "content": f"The final result is {row['answer']}."})
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
    ap.add_argument("--multi", default="/mnt/data/projects/chap11/agent_math/data/train_multistep.jsonl")
    ap.add_argument("--single", default="")
    ap.add_argument("--out", default="/mnt/data/projects/chap11/agent_math/models/agent_sft_multistep")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--exp", default="agent_sft_multistep")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    multi = [json.loads(l) for l in open(args.multi)]
    rows = multi
    if args.single:
        single = [json.loads(l) for l in open(args.single)][:200]
        rows += single

    schema = tool_schema()
    ds = []
    for r in rows:
        ds.append({"messages": to_messages(r), "tools": [schema]})

    ds = datasets.Dataset.from_list(ds)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    sample = tok.apply_chat_template(ds[0]["messages"], tools=ds[0]["tools"], tokenize=False)
    print("SAMPLE_RENDER len:", len(sample))
    print(sample[:600])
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
    print("AGENT_SFT_MULTISTEP_OK")


if __name__ == "__main__":
    main()
