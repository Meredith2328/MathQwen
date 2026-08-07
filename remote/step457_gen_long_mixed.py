"""Long-tail mixed training data: chains 8-20 + sums 8-12 (500 samples)."""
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
    rng = random.Random(7070)
    train = []
    for _ in range(380):
        L = rng.choices([8, 10, 12, 14, 16, 18, 20],
                        weights=[0.15, 0.2, 0.2, 0.15, 0.12, 0.1, 0.08])[0]
        q, exprs, vals = make_chain(L, rng)
        train.append(row(q, exprs, vals, "chain", L))
    for _ in range(120):
        N = rng.choices([8, 10, 12], weights=[0.4, 0.35, 0.25])[0]
        q, exprs, vals = make_sum(N, rng)
        train.append(row(q, exprs, vals, "sum", N))
    rng.shuffle(train)
    with open(os.path.join(OUT, "train_long_mixed.jsonl"), "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("train_long_mixed:", len(train), Counter((r["kind"], r["length"]) for r in train))


if __name__ == "__main__":
    main()
