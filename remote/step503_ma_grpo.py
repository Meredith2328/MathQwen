"""GRPO for MultiApp-Agent (text-based tool calling RL).

The model generates the full tool-call sequence as text (<tool_call> JSON per
step).  The reward function replays every call against a deterministic State
and scores:
  * +0.1 valid tool-call format
  * +0.45 per position with the expert's tool name (over the plan prefix)
  * +0.20 per position with normalized-equal arguments
  * +0.30 if the execution-based verifier passes
  (cap 1.0)

Because the `web` app is absent from the training schema/data, any gain on
test tasks that use it must come from transferable tool selection/planning.
"""
import argparse
import json
import os
import re
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

sys_path = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
sys.path.insert(0, sys_path)
from step500_ma_bench import State, execute, verify_instance


def extract_tool_calls(text):
    calls = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL):
        try:
            d = json.loads(m.group(1))
            calls.append((d.get("name"), d.get("arguments", {})))
        except Exception:
            continue
    return calls


def extract_tool_calls_tolerant(text):
    calls = extract_tool_calls(text)
    seen = {(n, json.dumps(a, sort_keys=True)) for n, a in calls}
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
            if isinstance(obj, dict) and "name" in obj and isinstance(obj.get("arguments"), dict):
                key = (obj["name"], json.dumps(obj["arguments"], sort_keys=True))
                if key not in seen:
                    seen.add(key)
                    calls.append((obj["name"], obj["arguments"]))
        except Exception:
            continue
    return calls


def to_text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        return c.get("content", "") if isinstance(c.get("content"), str) else str(c)
    if isinstance(c, list):
        parts = []
        for item in c:
            if isinstance(item, dict):
                parts.append(item.get("content", "") if isinstance(item.get("content"), str) else str(item))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(c)


def parse_completion(c):
    calls = []
    text_parts = []
    if isinstance(c, list):
        for msg in c:
            if not isinstance(msg, dict):
                text_parts.append(str(msg))
                continue
            role = msg.get("role")
            if role == "assistant":
                for t in msg.get("tool_calls") or []:
                    fn = t.get("function", {})
                    calls.append((fn.get("name"), fn.get("arguments", {})))
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    text_parts.append(content)
                elif isinstance(content, list):
                    text_parts.append(str(content))
                reasoning = msg.get("reasoning_content") or msg.get("thinking") or ""
                if isinstance(reasoning, str) and reasoning.strip():
                    text_parts.append(reasoning)
            else:
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    text_parts.append(content)
    else:
        text_parts.append(to_text(c))
    text = "\n".join(text_parts)
    if not calls:
        calls = extract_tool_calls_tolerant(text)
    return calls, text


def norm(v):
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return repr(float(v)) if isinstance(v, float) else str(v)
    return str(v).strip().lower()


def args_eq(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(args_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(args_eq(a[k], b[k]) for k in a)
    if a is None or b is None:
        return a is None and b is None
    try:
        if float(a) == float(b):
            return True
    except Exception:
        pass
    return norm(a) == norm(b)


def make_reward_fn():
    def reward_fn(prompts, completions, steps=None, params=None, **kwargs):
        steps = steps if steps is not None else [None] * len(completions)
        params = params if params is not None else [None] * len(completions)
        rewards = []
        for c, plan, par in zip(completions, steps, params):
            calls, _ = parse_completion(c)
            r = 0.0
            if calls:
                r += 0.05
            if isinstance(plan, str):
                plan = json.loads(plan)
            if isinstance(par, str):
                par = json.loads(par)
            plan = plan or []
            st = State()
            executed = []
            errs = 0
            for name, args in calls:
                executed.append((name, args))
                out = execute(st, name, args)
                if out.startswith("ERROR"):
                    errs += 1
            n = min(len(executed), len(plan))
            for i in range(n):
                if executed[i][0] == plan[i]["tool"]:
                    r += 0.40
                    if args_eq(executed[i][1], plan[i]["args"]):
                        r += 0.15
            inst = {"id": "rl", "tag": (par or {}).get("__tag__", ""), "params": par or {}}
            if inst["tag"]:
                ok, _ = verify_instance(st, inst)
                if ok:
                    r += 0.40
            # discourage degenerate extra calls / error spam
            extra = max(0, len(executed) - len(plan))
            r -= 0.02 * extra
            r -= 0.05 * errs
            rewards.append(max(0.0, min(1.0, r)))
        return rewards
    return reward_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/data/models/Qwen3-0.6B")
    ap.add_argument("--init-adapter", default="/mnt/data/projects/chap11/ma_bench/models/ma_sft")
    ap.add_argument("--data", default="/mnt/data/projects/chap11/ma_bench/data/train.jsonl")
    ap.add_argument("--tools", default="/mnt/data/projects/chap11/ma_bench/data/tools_train.json")
    ap.add_argument("--out", default="/mnt/data/projects/chap11/ma_bench/models/ma_grpo")
    ap.add_argument("--n-train", type=int, default=234)
    ap.add_argument("--max-steps", type=int, default=90)
    ap.add_argument("--exp", default="ma_grpo")
    ap.add_argument("--num-gen", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.1)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--max-completion", type=int, default=3072)
    ap.add_argument("--per-device-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    tools = json.load(open(args.tools))
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset("json", data_files=args.data, split="train")
    # balanced subset across the 18 train tags
    from collections import defaultdict
    by_tag = defaultdict(list)
    for r in ds:
        by_tag[r["tag"]].append(r)
    per = max(1, args.n_train // len(by_tag))
    selected = []
    for tag, rows in sorted(by_tag.items()):
        selected.extend(rows[:per])
    selected = selected[:args.n_train]

    def fmt(row):
        par = dict(row["params"])
        par["__tag__"] = row["tag"]
        sys_msg = ("You are an AI agent. Solve the user's task by calling tools one at a time. "
                   "Each tool call must be wrapped as <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>. "
                   "After the tool response, continue with the next tool call. "
                   "When the task is finished, reply with a short final message and stop.")
        prompt_text = tok.apply_chat_template(
            [{"role": "system", "content": sys_msg},
             {"role": "user", "content": row["query"]}],
            tools=tools, tokenize=False)
        return {
            "prompt": prompt_text,
            "steps": json.dumps(row["steps"], ensure_ascii=False),
            "params": json.dumps(par, ensure_ascii=False),
        }

    from datasets import Dataset
    ds = Dataset.from_list([fmt(r) for r in selected])
    print("GRPO n_train:", len(ds), "tags:", len(by_tag))

    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", use_cache=False,
    )
    peft_config = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    if args.init_adapter and args.init_adapter != "__none__":
        # TRL 1.9's "ref adapter" machinery for a loaded PeftModel can train
        # without persisting updates to the saved "default" adapter.  Work
        # around it: merge the warmup adapter into the base and train a fresh
        # LoRA on top (reference logprobs = merged SFT policy).
        warm = PeftModel.from_pretrained(model, args.init_adapter)
        model = warm.merge_and_unload()
        print("MERGED_INIT_ADAPTER", args.init_adapter, flush=True)
    cfg = GRPOConfig(
        output_dir=args.out,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        generation_batch_size=args.num_gen,
        learning_rate=args.lr,
        beta=args.beta,
        num_generations=args.num_gen,
        max_completion_length=args.max_completion,
        max_steps=args.max_steps,
        logging_steps=1,
        save_steps=30,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        optim="adamw_torch",
        report_to="wandb" if args.wandb else "none",
        run_name=args.exp,
        seed=42,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[make_reward_fn()],
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
        peft_config=peft_config,
    )
    trainer.train()
    # TRL adds a frozen "ref" adapter for KL when starting from a loaded
    # PeftModel; the training updates happen on the "default" adapter but the
    # trainer may save with the wrong adapter active. Force "default" first.
    try:
        trainer.model.set_adapter("default")
        trainer.model.delete_adapter("ref")
    except Exception as e:
        print("adapter switch warning:", e, flush=True)
    trainer.model.save_pretrained(args.out)
    # sanity: saved adapter must differ from the initial adapter
    import hashlib
    import os
    h_init = None
    if args.init_adapter != "__none__" and os.path.isdir(args.init_adapter):
        p = os.path.join(args.init_adapter, "adapter_model.safetensors")
        if os.path.exists(p):
            h_init = hashlib.md5(open(p, "rb").read()).hexdigest()
    p_out = os.path.join(args.out, "adapter_model.safetensors")
    h_out = hashlib.md5(open(p_out, "rb").read()).hexdigest() if os.path.exists(p_out) else None
    print("ADAPTER_HASH_INIT", h_init, "ADAPTER_HASH_OUT", h_out, flush=True)
    if h_init and h_out and h_init == h_out:
        print("WARNING: saved adapter identical to init adapter (save may have failed)", flush=True)
    print("MA_GRPO_OK", args.out)


if __name__ == "__main__":
    main()
