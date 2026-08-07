"""Chain-length ceiling exploration data.

test_ceiling.jsonl : lengths [6,8,10,12,16,20,24] chains + [6,8,10]-term sums,
                     15 samples per config (for the accuracy-vs-length curve).
train_mixed.jsonl  : chains of length [4,6,8,10,12] + sums with [4,6,8] terms,
                     500 samples total (teaches a length-agnostic tool loop).
"""
import json
import os
import random

OUT = "/mnt/data/projects/chap11/agent_math/data"
os.makedirs(OUT, exist_ok=True)


def make_chain(n, rng):
    exprs = []
    vals = []
    a = rng.randint(100000, 999999)
    b = rng.randint(1000, 9999)
    exprs.append(f"{a} * {b}")
    vals.append(eval(exprs[0]))
    for i in range(1, n):
        if i % 2 == 1:
            c = rng.randint(10000, 999999)
            exprs.append(f"{vals[-1]} + {c}")
        else:
            d = rng.randint(11, 999)
            exprs.append(f"{vals[-1]} * {d}")
        vals.append(eval(exprs[-1]))
    ops = [f"first compute {a} * {b}"]
    for i in range(1, n):
        if i % 2 == 1:
            ops.append(f"then add {exprs[i].split()[-1]}")
        else:
            ops.append(f"then multiply by {exprs[i].rsplit(' ', 1)[-1]}")
    q = "Work step by step with the calculator: " + ", ".join(ops) + \
        ". Use the calculator tool for each step and report the final answer."
    return q, exprs, vals


def make_sum(n, rng):
    terms = []
    vals = []
    for _ in range(n):
        a = rng.randint(100000, 999999)
        b = rng.randint(1000, 9999)
        e = f"{a} * {b}"
        terms.append(e)
        vals.append(eval(e))
    total = sum(vals)
    exprs = terms + [f"{' + '.join(str(v) for v in vals)}"]
    out_vals = vals + [total]
    q = ("Work step by step with the calculator: compute " + ", ".join(terms) +
         f" separately with the calculator, then compute the total of the {n} products. "
         "Use the calculator tool for each step and report the final answer.")
    return q, exprs, out_vals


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
    rng = random.Random(3030)
    # ---- ceiling test ----
    test = []
    for L in [6, 8, 10, 12, 16, 20, 22, 24, 26, 28]:
        for _ in range(15):
            q, exprs, vals = make_chain(L, rng)
            test.append(row(q, exprs, vals, "chain", L))
    for N in [6, 8, 10, 12]:
        for _ in range(15):
            q, exprs, vals = make_sum(N, rng)
            test.append(row(q, exprs, vals, "sum", N))
    with open(os.path.join(OUT, "test_ceiling.jsonl"), "w", encoding="utf-8") as f:
        for r in test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("test_ceiling:", len(test), "samples")

    # ---- mixed-length train ----
    train = []
    for _ in range(380):
        L = rng.choices([4, 6, 8, 10, 12, 14], weights=[0.15, 0.2, 0.2, 0.2, 0.15, 0.1])[0]
        q, exprs, vals = make_chain(L, rng)
        train.append(row(q, exprs, vals, "chain", L))
    for _ in range(170):
        N = rng.choices([4, 6, 8, 10], weights=[0.35, 0.3, 0.2, 0.15])[0]
        q, exprs, vals = make_sum(N, rng)
        train.append(row(q, exprs, vals, "sum", N))
    rng.shuffle(train)
    with open(os.path.join(OUT, "train_mixed.jsonl"), "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("train_mixed:", len(train), Counter((r["kind"], r["length"]) for r in train))


if __name__ == "__main__":
    main()
