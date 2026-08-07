"""Generate multi-step calculator-agent tasks that REQUIRE multiple tool calls.

Task types:
  chain3 : compute A*B, then add C, then multiply by D (3 sequential calls)
  chain2 : compute A*B, then subtract C (2 calls)
  sum2   : compute A*B and C*D, then total them (3 calls)

Each row carries the full step plan (expressions and expected intermediate
results) so RL can use process rewards.
"""
import json
import os
import random

OUT = "/mnt/data/projects/chap11/agent_math/data"
os.makedirs(OUT, exist_ok=True)


def build_chain3(rng):
    a = rng.randint(100000, 999999)
    b = rng.randint(1000, 9999)
    c = rng.randint(10000, 999999)
    d = rng.randint(11, 999)
    e1 = f"{a} * {b}"
    r1 = eval(e1)
    e2 = f"{r1} + {c}"
    r2 = eval(e2)
    e3 = f"{r2} * {d}"
    r3 = eval(e3)
    q = (
        f"Work step by step with the calculator: first compute {a} * {b}, "
        f"then add {c} to that result, then multiply the new result by {d}. "
        "Use the calculator tool for each step and report the final answer."
    )
    return q, [e1, e2, e3], [r1, r2, r3], r3


def build_chain2(rng):
    a = rng.randint(100000, 999999)
    b = rng.randint(1000, 9999)
    c = rng.randint(10000, 999999)
    e1 = f"{a} * {b}"
    r1 = eval(e1)
    e2 = f"{r1} - {c}"
    r2 = eval(e2)
    q = (
        f"Work step by step with the calculator: first compute {a} * {b}, "
        f"then subtract {c} from that result. Use the calculator tool for each step "
        "and report the final answer."
    )
    return q, [e1, e2], [r1, r2], r2


def build_sum2(rng):
    a = rng.randint(100000, 999999)
    b = rng.randint(1000, 9999)
    c = rng.randint(100000, 999999)
    d = rng.randint(1000, 9999)
    e1 = f"{a} * {b}"
    r1 = eval(e1)
    e2 = f"{c} * {d}"
    r2 = eval(e2)
    e3 = f"{r1} + {r2}"
    r3 = eval(e3)
    q = (
        f"Work step by step with the calculator: compute {a} * {b} and {c} * {d} "
        "separately with the calculator, then compute the total of the two products. "
        "Use the calculator tool for each step and report the final answer."
    )
    return q, [e1, e2, e3], [r1, r2, r3], r3


def build(n, rng):
    builders = [build_chain3, build_sum2, build_chain2]
    weights = [0.45, 0.35, 0.2]
    rows = []
    for _ in range(n):
        fn = rng.choices(builders, weights=weights)[0]
        q, exprs, vals, ans = fn(rng)
        rows.append({
            "query": q,
            "answer": str(ans),
            "exprs": exprs,
            "steps": [{"expression": e, "value": str(v)} for e, v in zip(exprs, vals)],
        })
    return rows


def main():
    rng = random.Random(42)
    train = build(400, rng)
    test = build(120, rng)
    with open(os.path.join(OUT, "train_multistep.jsonl"), "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "test_multistep.jsonl"), "w", encoding="utf-8") as f:
        for r in test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("train:", len(train), "test:", len(test))
    for r in train[:2]:
        print(r["query"][:90], "->", r["answer"], "| steps:", len(r["steps"]))
    # distribution check
    from collections import Counter
    print(Counter(len(r["steps"]) for r in train))


if __name__ == "__main__":
    main()
