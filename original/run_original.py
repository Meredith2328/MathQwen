"""Runner for the hello-agents (original case) experiments.

Usage:
  python run_original.py sft --out-dir ... --max-samples 10 --epochs 1 --batch-size 2
  python run_original.py grpo --out-dir ... --max-samples 5 --epochs 1 --batch-size 8 \
      --reward accuracy|length_penalty|step --model Qwen/Qwen3-0.6B
  python run_original.py pipeline --root-dir ...  # SFT -> GRPO -> eval (config.json style)
"""

import argparse
import json
import sys
import time

import torch
from hello_agents.tools import RLTrainingTool
from hello_agents.rl import (
    create_accuracy_reward,
    create_length_penalty_reward,
    create_step_reward,
)
from hello_agents.rl.utils import TrainingConfig
import hello_agents.rl.trainers as _ha_trainers

# hello-agents 0.2.5 defaults to fp16, but on Blackwell (sm_120) transformers 5.x
# autocasts to bf16 -> GradScaler crash. Switch the wrapper configs to bf16 (native on 5090).
def _force_bf16(self):
    self.config.use_fp16 = False
    self.config.use_bf16 = True

_orig_sft_train = _ha_trainers.SFTTrainerWrapper.train
def _sft_train(self):
    _force_bf16(self)
    return _orig_sft_train(self)
_ha_trainers.SFTTrainerWrapper.train = _sft_train

_orig_grpo_train = _ha_trainers.GRPOTrainerWrapper.train
def _grpo_train(self):
    _force_bf16(self)
    return _orig_grpo_train(self)
_ha_trainers.GRPOTrainerWrapper.train = _grpo_train


def make_reward(name: str):
    base = create_accuracy_reward()
    if name == "accuracy":
        return base
    if name == "length_penalty":
        return create_length_penalty_reward(base, max_length=1024, penalty_weight=0.1)
    if name == "step":
        return create_step_reward(base, step_bonus=0.1)
    raise ValueError(name)


def train(tool, config: dict) -> dict:
    t0 = time.time()
    result = tool.run(config)
    dt = time.time() - t0
    data = json.loads(result)
    data["wall_time_s"] = round(dt, 2)
    return data


def cmd_sft(args):
    tool = RLTrainingTool()
    config = {
        "action": "train",
        "algorithm": "sft",
        "model_name": args.model,
        "output_dir": args.out_dir,
        "max_samples": args.max_samples,
        "num_epochs": args.epochs,
        "batch_size": args.batch_size,
        "use_lora": True,
        "use_wandb": False,
        "use_tensorboard": True,
    }
    res = train(tool, config)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_grpo(args):
    tool = RLTrainingTool()
    config = {
        "action": "train",
        "algorithm": "grpo",
        "model_name": args.model,
        "output_dir": args.out_dir,
        "max_samples": args.max_samples,
        "num_epochs": args.epochs,
        "batch_size": args.batch_size,
        "use_lora": True,
        "use_wandb": False,
        "use_tensorboard": True,
        "custom_reward": make_reward(args.reward),
    }
    res = train(tool, config)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_pipeline(args):
    tool = RLTrainingTool()
    sft_dir = args.root_dir + "/sft_model"
    grpo_dir = args.root_dir + "/grpo_model"
    sft_res = train(tool, {
        "action": "train", "algorithm": "sft", "model_name": args.model,
        "output_dir": sft_dir, "max_samples": args.max_samples, "num_epochs": args.epochs,
        "batch_size": args.batch_size, "use_lora": True,
        "use_wandb": False, "use_tensorboard": True,
    })
    print("SFT done:", json.dumps(sft_res, ensure_ascii=False))
    grpo_res = train(tool, {
        "action": "train", "algorithm": "grpo", "model_name": sft_dir,
        "output_dir": grpo_dir, "max_samples": args.max_samples, "num_epochs": args.epochs,
        "batch_size": args.batch_size, "use_lora": True,
        "use_wandb": False, "use_tensorboard": True,
        "custom_reward": make_reward("accuracy"),
    })
    print("GRPO done:", json.dumps(grpo_res, ensure_ascii=False))
    print(json.dumps({"sft": sft_res, "grpo": grpo_res}, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sft", "grpo", "pipeline"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="Qwen/Qwen3-0.6B")
        p.add_argument("--out-dir", default=None)
        p.add_argument("--root-dir", default=None)
        p.add_argument("--max-samples", type=int, default=100)
        p.add_argument("--epochs", type=int, default=2)
        p.add_argument("--batch-size", type=int, default=2)
        p.add_argument("--reward", default="accuracy",
                       choices=["accuracy", "length_penalty", "step"])
    args = ap.parse_args()
    print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(),
          "cap:", torch.cuda.get_device_capability() if torch.cuda.is_available() else None,
          file=sys.stderr)
    if args.cmd == "sft":
        cmd_sft(args)
    elif args.cmd == "grpo":
        cmd_grpo(args)
    else:
        cmd_pipeline(args)


if __name__ == "__main__":
    main()
