"""SFT warmup on multi-tool agent trajectories (calculator + currency + unit)."""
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


RATES = {
    ("USD", "EUR"): 0.92, ("EUR", "USD"): 1.087, ("USD", "CNY"): 7.25, ("CNY", "USD"): 0.138,
    ("EUR", "CNY"): 7.88, ("CNY", "EUR"): 0.127, ("USD", "GBP"): 0.79, ("GBP", "USD"): 1.266,
}
UNITS = {
    ("miles", "km"): 1.60934, ("km", "m"): 1000.0, ("m", "cm"): 100.0,
    ("kg", "lb"): 2.20462, ("lb", "kg"): 0.453592, ("inch", "cm"): 2.54, ("cm", "inch"): 0.393701,
}


def currency_converter(amount: str, from_currency: str, to_currency: str) -> str:
    """Convert an amount between currencies.

    Args:
        amount: Amount to convert.
        from_currency: Source currency code.
        to_currency: Target currency code.
    """
    rate = RATES.get((from_currency.upper(), to_currency.upper()), 1.0)
    return f"{round(float(amount) * rate, 2):.2f} {to_currency.upper()}"


def unit_converter(value: str, from_unit: str, to_unit: str) -> str:
    """Convert a value between units.

    Args:
        value: Numeric value to convert.
        from_unit: Source unit.
        to_unit: Target unit.
    """
    rate = UNITS.get((from_unit.lower(), to_unit.lower()), 1.0)
    return f"{round(float(value) * rate, 6):.6f} {to_unit.lower()}"


TOOLS = [calculator, currency_converter, unit_converter]
TOOL_MAP = {t.__name__: t for t in TOOLS}


def tool_schema():
    from transformers.utils.chat_template_utils import get_json_schema
    return [get_json_schema(t) for t in TOOLS]


def to_messages(row):
    msgs = [{"role": "user", "content": row["query"] + "\nUse the tools to work step by step."}]
    for i, st in enumerate(row["steps"]):
        tool = st["tool"]
        args = st["arguments"]
        args_json = json.dumps(args, ensure_ascii=False)
        think = f"Step {i+1}: use the {tool} tool."
        msgs.append({
            "role": "assistant",
            "content": f"<think>\n{think}\n</think>\n<tool_call>\n{{\"name\": \"{tool}\", \"arguments\": {args_json}}}\n</tool_call>",
        })
        out = TOOL_MAP[tool](**args)
        msgs.append({"role": "user", "content": f"<tool_response>{out}</tool_response>"})
    msgs.append({"role": "assistant", "content": f"The final result is {row['answer']}."})
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
    ap.add_argument("--data", default="/mnt/data/projects/chap11/agent_math/data/train_multitool.jsonl")
    ap.add_argument("--out", default="/mnt/data/projects/chap11/agent_math/models/agent_sft_multitool")
    ap.add_argument("--epochs", type=float, default=4.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--exp", default="agent_sft_multitool")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data)]
    schemas = tool_schema()
    ds = datasets.Dataset.from_list(
        [{"messages": to_messages(r), "tools": schemas} for r in rows]
    )

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    sample = tok.apply_chat_template(ds[0]["messages"], tools=ds[0]["tools"], tokenize=False)
    print("SAMPLE_RENDER len:", len(sample))
    print(sample[:500])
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
        per_device_train_batch_size=4,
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
    trainer = SFTTrainer(
        model=model, args=cfg, train_dataset=ds,
        processing_class=tok, peft_config=lora,
    )
    trainer.train()
    trainer.save_model(args.out)
    print("AGENT_SFT_MULTITOOL_OK")


if __name__ == "__main__":
    main()
