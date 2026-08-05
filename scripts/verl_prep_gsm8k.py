"""Prepare GSM8K parquet for verl (standalone, no verl import needed)."""

import os
import re

from datasets import load_from_disk


def extract_solution(solution_str):
    m = re.search(r"#### (\-?[0-9\.\,]+)", solution_str)
    assert m is not None, solution_str
    return m.group(0).split("#### ")[1].replace(",", "")


INSTRUCTION = "Let's think step by step and output the final answer after \"####\"."


def process(split, ds):
    rows = []
    for idx, ex in enumerate(ds):
        q = ex["question"]
        a = ex["answer"]
        sol = extract_solution(a)
        rows.append({
            "data_source": "openai/gsm8k",
            "prompt": [{"role": "user", "content": q + " " + INSTRUCTION}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": sol},
            "extra_info": {"split": split, "index": idx, "answer": a, "question": q},
        })
    return rows


def main():
    out = "/mnt/data/projects/chap11/verl/data"
    os.makedirs(out, exist_ok=True)
    ds = load_from_disk("/mnt/data/datasets/gsm8k")
    train_rows = process("train", ds["train"])
    test_rows = process("test", ds["test"])

    from datasets import Dataset
    Dataset.from_list(train_rows).to_parquet(os.path.join(out, "train.parquet"))
    Dataset.from_list(test_rows).to_parquet(os.path.join(out, "test.parquet"))
    print("full train/test written:", len(train_rows), len(test_rows))

    Dataset.from_list(train_rows[:500]).to_parquet(os.path.join(out, "train500.parquet"))
    Dataset.from_list(test_rows[:500]).to_parquet(os.path.join(out, "test500.parquet"))
    print("500-subsets written")


if __name__ == "__main__":
    main()
