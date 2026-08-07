"""Longer calculator chains: 6- and 8-step chains, 5- and 6-product sums.

These require threading 5-7 intermediate results, pushing beyond the
4-5 step ceiling of the Hard benchmark.
"""
import json
import os
import random

OUT = "/mnt/data/projects/chap11/agent_math/data"
os.makedirs(OUT, exist_ok=True)


def build_chain(n, rng):
    """Alternating * and + steps, starting with *."""
    exprs = []
    vals = []
    a = rng.randint(100000, 999999)
    b = rng.randint(1000, 9999)
    e = f"{a} * {b}"
    exprs.append(e)
    vals.append(eval(e))
    for i in range(1, n):
        if i % 2 == 1:
            c = rng.randint(10000, 999999)
            e = f"{vals[-1]} + {c}"
        else:
            d = rng.randint(11, 999)
            e = f"{vals[-1]} * {d}"
        exprs.append(e)
        vals.append(eval(e))
    ops_desc = []
    ops_desc.append(f"first compute {a} * {b}")
    for i in range(1, n):
        op = "add" if i % 2 == 1 else "multiply by"
        num = exprs[i].split()[-1] if i % 2 == 1 else exprs[i].rsplit(" ", 1)[-1]
        ops_desc.append(f"then {op} {num}")
    q = "Work step by step with the calculator: " + ", ".join(ops_desc) + \
        ". Use the calculator tool for each step and report the final answer."
    return q, exprs, vals


def build_sum(n, rng):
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
    q = (
        "Work step by step with the calculator: compute "
        + ", ".join(terms)
        + f" separately with the calculator, then compute the total of the {n} products. "
        "Use the calculator tool for each step and report the final answer."
    )
    return q, exprs, out_vals


def build(n_train, rng):
    rows = []
    builders = [
        lambda r: build_chain(6, r), lambda r: build_chain(8, r),
        lambda r: build_sum(5, r), lambda r: build_sum(6, r),
    ]
    weights = [0.3, 0.3, 0.2, 0.2]
    for _ in range(n_train):
        fn = rng.choices(builders, weights=weights)[0]
        q, exprs, vals = fn(rng)
        rows.append({
            "query": q,
            "answer": str(vals[-1]),
            "exprs": exprs,
            "steps": [{"expression": e, "value": str(v)} for e, v in zip(exprs, vals)],
        })
    return rows


def main():
    rng = random.Random(2026)
    train = build(400, rng)
    test = build(120, rng)
    for name, rows in [("train_longchain.jsonl", train), ("test_longchain.jsonl", test)]:
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("train:", len(train), "test:", len(test))
    print(Counter(len(r["steps"]) for r in train))
    for r in train[:2]:
        print(r["query"][:110], "->", r["answer"], "| steps:", len(r["steps"]))


if __name__ == "__main__":
    main()
