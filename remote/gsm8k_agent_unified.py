# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Patched for the unified protocol: prompt and reward use the same numeric
# extraction as chap11/common/gsm8k_eval.py (Final Answer:/####/last-numeric),
# tolerance 1e-4, reward = 1 if extracted answer matches golden numeric else 0.
# This fixes the default \boxed-only reward which is almost always 0 for
# Qwen3-0.6B (format_reward=negative_reward=0), causing near-zero gradients.

import random
import re

import datasets

from .math_agent import MathAgent

raw_dataset = datasets.load_dataset("openai/gsm8k", "main")

TRAIN_SIZE = 7473
TEST_SIZE = 1319

train_dataset = raw_dataset["train"]
test_dataset = raw_dataset["test"]

assert (
    len(train_dataset) == TRAIN_SIZE
), f"GSM8K loading error: expected {TRAIN_SIZE} samples but got {len(train_dataset)}"
assert (
    len(test_dataset) == TEST_SIZE
), f"GSM8K loading error: expected {TEST_SIZE} samples but got {len(test_dataset)}"


def _extract_answer(text: str):
    patterns = [
        r"Final Answer:\s*([^\n]+)",
        r"####\s*([^\n]+)",
        r"因此，?\s*(?:答案[是为])?\s*([^\n]+)",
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


def _normalize(ans):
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


def _is_correct(pred, truth, tol=1e-4):
    p, t = _normalize(pred), _normalize(truth)
    if p is None or t is None:
        return (pred or "").strip().lower() == (truth or "").strip().lower()
    return abs(p - t) < tol


class GSM8KAgent(MathAgent):
    def __init__(
        self,
        answer_format: str = "boxed",
        format_reward: float = 0.0,
        negative_reward: float = 0.0,
        partial_end_reward: float = 0.0,
        **kwargs,
    ):
        super().__init__(
            answer_format=answer_format,
            format_reward=format_reward,
            negative_reward=negative_reward,
            partial_end_reward=partial_end_reward,
            **kwargs,
        )
        self.env_id: str = "gsm8k"

    def reformat_datum(self, datum: dict) -> dict:
        return {
            "problem": datum["question"],
            "answer": datum["answer"],
            "numeric_answer": datum["answer"].split("#### ")[-1],
        }

    def get_dataset(self, validation: bool = False):
        return train_dataset if not validation else test_dataset

    async def evaluation_prompts(
        self, num_prompts: int, validation: bool = False
    ) -> list[tuple[str, dict]]:
        dataset = self.get_dataset(validation)
        return [
            (self.make_prefix(**golden), golden)
            for golden in [self.reformat_datum(dataset[i]) for i in range(num_prompts)]
        ]

    async def get_prompt(self, validation=False) -> tuple[str, dict]:
        dataset = self.get_dataset(validation)
        golden = dataset[random.randrange(len(dataset))]
        golden = self.reformat_datum(golden)
        prompt = self.make_prefix(**golden)
        return prompt, golden

    def make_prefix(self, problem_key: str = "problem", **kwargs) -> str:
        problem = kwargs.get(problem_key, "")
        return (
            "<|im_start|>user\n"
            "Solve the following math problem step by step. "
            "Put the final numeric answer on the last line starting with 'Final Answer:'.\n\n"
            f"Question: {problem}\n"
            "<|im_end|>\n<|im_start|>assistant\n"
        )

    async def get_reward(self, response, golden: dict, finish_reason: str) -> float:
        return self.compute_score(
            response, golden, golden_key="numeric_answer", finish_reason=finish_reason
        )

    def compute_score(
        self,
        response: str,
        golden: dict,
        finish_reason: str,
        golden_key: str = "answer",
    ) -> float:
        pred = _extract_answer(response)
        truth = str(golden.get(golden_key, ""))
        return 1.0 if _is_correct(pred, truth) else 0.0


# pytest
