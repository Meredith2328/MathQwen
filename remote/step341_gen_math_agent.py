"""Synthetic arithmetic word problems that REQUIRE a calculator tool (multi-turn agent)."""
import json
import os
import random

OUT = "/mnt/data/projects/chap11/agent_math/data"
os.makedirs(OUT, exist_ok=True)
seed = int(os.environ.get("AGENT_MATH_SEED", "42"))
out_name = os.environ.get("AGENT_MATH_OUT", "")
rng = random.Random(seed)


def make_case():
    t = rng.choice(["mul_add", "mul_sub", "sum_mul", "big_square"])
    if t == "mul_add":
        a, b = rng.randint(12345, 98765), rng.randint(1234, 9876)
        c = rng.randint(1111, 99999)
        expr = f"{a} * {b} + {c}"
        q = f"Calculate the following step by step using the calculator: {a} * {b} + {c}. What is the result?"
    elif t == "mul_sub":
        a, b = rng.randint(12345, 98765), rng.randint(1234, 9876)
        c = rng.randint(1111, 99999)
        expr = f"{a} * {b} - {c}"
        q = f"Using the calculator, compute {a} * {b} - {c}. What is the result?"
    elif t == "sum_mul":
        a, b, c = (rng.randint(12345, 98765) for _ in range(3))
        expr = f"({a} + {b}) * {c}"
        q = f"Please compute ({a} + {b}) * {c} with the calculator. What is the result?"
    else:
        a = rng.randint(1234, 9999)
        expr = f"{a} * {a}"
        q = f"Compute {a} * {a} using the calculator. What is the result?"
    ans = eval(expr)
    return {"query": q, "answer": str(ans), "expr": expr}


def build(n):
    return [make_case() for _ in range(n)]


train = build(300)
test = build(100)


def write(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


write(train, os.path.join(OUT, "train.jsonl"))
write(test, os.path.join(OUT, out_name if out_name else "test.jsonl"))
print("train:", len(train), "test:", len(test))
for r in test[:3]:
    print(r["query"][:80], "->", r["answer"])
