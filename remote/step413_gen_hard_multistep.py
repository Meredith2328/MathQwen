"""Harder multi-step calculator tasks: 4-5 step chains and multi-product totals.

These require the agent to thread 3-4 intermediate results and accumulate
correctly, which stresses the tool-use loop beyond simple 2-3 step templates.
"""
import json
import os
import random

OUT = "/mnt/data/projects/chap11/agent_math/data"
os.makedirs(OUT, exist_ok=True)


def build_chain4(rng):
    a = rng.randint(100000, 999999)
    b = rng.randint(1000, 9999)
    c = rng.randint(10000, 999999)
    d = rng.randint(11, 999)
    e = rng.randint(10000, 999999)
    exprs = [f"{a} * {b}"]
    vals = [eval(exprs[0])]
    exprs.append(f"{vals[-1]} + {c}")
    vals.append(eval(exprs[-1]))
    exprs.append(f"{vals[-1]} * {d}")
    vals.append(eval(exprs[-1]))
    exprs.append(f"{vals[-1]} + {e}")
    vals.append(eval(exprs[-1]))
    q = (
        f"Work step by step with the calculator: first compute {a} * {b}, then add {c} to the result, "
        f"then multiply by {d}, then add {e}. Use the calculator tool for each step and report the final answer."
    )
    return q, exprs, vals


def build_chain5(rng):
    a = rng.randint(100000, 999999)
    b = rng.randint(1000, 9999)
    c = rng.randint(10000, 999999)
    d = rng.randint(11, 999)
    e = rng.randint(10000, 999999)
    f = rng.randint(11, 999)
    exprs = [f"{a} * {b}"]
    vals = [eval(exprs[0])]
    exprs.append(f"{vals[-1]} + {c}")
    vals.append(eval(exprs[-1]))
    exprs.append(f"{vals[-1]} * {d}")
    vals.append(eval(exprs[-1]))
    exprs.append(f"{vals[-1]} + {e}")
    vals.append(eval(exprs[-1]))
    exprs.append(f"{vals[-1]} * {f}")
    vals.append(eval(exprs[-1]))
    q = (
        f"Work step by step with the calculator: first compute {a} * {b}, then add {c}, then multiply by {d}, "
        f"then add {e}, then multiply by {f}. Use the calculator tool for each step and report the final answer."
    )
    return q, exprs, vals


def build_sum3(rng):
    terms = []
    vals = []
    for _ in range(3):
        a = rng.randint(100000, 999999)
        b = rng.randint(1000, 9999)
        e = f"{a} * {b}"
        terms.append(e)
        vals.append(eval(e))
    total = sum(vals)
    exprs = terms + [f"{vals[0]} + {vals[1]} + {vals[2]}"]
    out_vals = vals + [total]
    q = (
        "Work step by step with the calculator: compute "
        + ", ".join(terms)
        + " separately with the calculator, then compute the total of the three products. "
        "Use the calculator tool for each step and report the final answer."
    )
    return q, exprs, out_vals


def build_sum4(rng):
    terms = []
    vals = []
    for _ in range(4):
        a = rng.randint(100000, 999999)
        b = rng.randint(1000, 9999)
        e = f"{a} * {b}"
        terms.append(e)
        vals.append(eval(e))
    total = sum(vals)
    exprs = terms + [f"{vals[0]} + {vals[1]} + {vals[2]} + {vals[3]}"]
    out_vals = vals + [total]
    q = (
        "Work step by step with the calculator: compute "
        + ", ".join(terms)
        + " separately with the calculator, then compute the total of the four products. "
        "Use the calculator tool for each step and report the final answer."
    )
    return q, exprs, out_vals


def build(n, rng):
    builders = [build_chain4, build_chain5, build_sum3, build_sum4]
    weights = [0.3, 0.3, 0.2, 0.2]
    rows = []
    for _ in range(n):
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
    rng = random.Random(7)
    train = build(400, rng)
    test = build(120, rng)
    with open(os.path.join(OUT, "train_hard.jsonl"), "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "test_hard.jsonl"), "w", encoding="utf-8") as f:
        for r in test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("train:", len(train), "test:", len(test))
    print(Counter(len(r["steps"]) for r in train))
    for r in train[:2]:
        print(r["query"][:100], "->", r["answer"], "| steps:", len(r["steps"]))


if __name__ == "__main__":
    main()
