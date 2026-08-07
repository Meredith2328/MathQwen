"""Balanced coverage data: chains 4-28 + sums 4-16, stratified per length bucket.

Goal: a single model that handles BOTH short and long chains (no short-chain
regression from training only on long chains).
"""
import json
import os
import random

from step446_gen_ceiling import make_chain, make_sum

OUT = "/mnt/data/projects/chap11/agent_math/data"


def row(q, exprs, vals, kind, length):
    return {
        "query": q,
        "answer": str(vals[-1]),
        "exprs": exprs,
        "steps": [{"expression": e, "value": str(v)} for e, v in zip(exprs, vals)],
        "kind": kind,
        "length": length,
    }


def main():
    rng = random.Random(9090)
    train = []
    # chains: every length 4..28 gets exactly 20 samples (stratified)
    for L in range(4, 29):
        for _ in range(20):
            q, exprs, vals = make_chain(L, rng)
            train.append(row(q, exprs, vals, "chain", L))
    # sums: 4,6,8,10,12,14,16 each 20 samples
    for N in [4, 6, 8, 10, 12, 14, 16]:
        for _ in range(20):
            q, exprs, vals = make_sum(N, rng)
            train.append(row(q, exprs, vals, "sum", N))
    rng.shuffle(train)
    with open(os.path.join(OUT, "train_balanced.jsonl"), "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("train_balanced:", len(train))
    print("chains:", Counter(r["length"] for r in train if r["kind"] == "chain"))
    print("sums:", Counter(r["length"] for r in train if r["kind"] == "sum"))


if __name__ == "__main__":
    main()
