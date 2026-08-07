"""Multi-tool calculator-agent tasks: calculator + currency_converter + unit_converter.

Each task needs 2 sequential tool calls, often with DIFFERENT tools, and requires
reading the tool output (a string like '2280.00 EUR') and threading the numeric
part into the next call. This tests genuine agentic tool selection and state
threading rather than a single-tool loop.
"""
import json
import os
import random

OUT = "/mnt/data/projects/chap11/agent_math/data"
os.makedirs(OUT, exist_ok=True)

RATES = {
    ("USD", "EUR"): 0.92,
    ("EUR", "USD"): 1.087,
    ("USD", "CNY"): 7.25,
    ("CNY", "USD"): 0.138,
    ("EUR", "CNY"): 7.88,
    ("CNY", "EUR"): 0.127,
    ("USD", "GBP"): 0.79,
    ("GBP", "USD"): 1.266,
}
UNITS = {
    ("miles", "km"): 1.60934,
    ("km", "m"): 1000.0,
    ("m", "cm"): 100.0,
    ("kg", "lb"): 2.20462,
    ("lb", "kg"): 0.453592,
    ("inch", "cm"): 2.54,
    ("cm", "inch"): 0.393701,
}


def currency_converter(amount, from_currency, to_currency):
    key = (from_currency.upper(), to_currency.upper())
    rate = RATES.get(key, 1.0)
    return f"{round(float(amount) * rate, 2):.2f} {to_currency.upper()}"


def unit_converter(value, from_unit, to_unit):
    key = (from_unit.lower(), to_unit.lower())
    rate = UNITS.get(key, 1.0)
    return f"{round(float(value) * rate, 6):.6f} {to_unit.lower()}"


def num_of(result):
    return float(result.split()[0])


def build_currency_tax(rng):
    a = rng.randint(500, 50000)
    rate = RATES[("USD", "EUR")]
    eur = round(a * rate, 2)
    final = round(eur * 1.1, 2)
    q = (
        f"Work step by step: convert {a} USD to EUR using the currency_converter tool, "
        f"then use the calculator to multiply the result by 1.1 (a 10% surcharge). "
        "Report the final amount in EUR."
    )
    steps = [
        {"tool": "currency_converter", "arguments": {"amount": str(a), "from_currency": "USD", "to_currency": "EUR"},
         "value": f"{eur:.2f}"},
        {"tool": "calculator", "arguments": {"expression": f"{eur} * 1.1"}, "value": f"{final:.2f}"},
    ]
    return q, steps, f"{final:.2f}"


def build_unit_chain(rng):
    a = rng.randint(1, 500)
    km = round(a * UNITS[("miles", "km")], 6)
    m = round(km * UNITS[("km", "m")], 6)
    q = (
        f"Work step by step: convert {a} miles to km using the unit_converter tool, "
        "then convert that result to meters using the unit_converter tool. "
        "Report the final distance in meters."
    )
    steps = [
        {"tool": "unit_converter", "arguments": {"value": str(a), "from_unit": "miles", "to_unit": "km"},
         "value": f"{km:.6f}"},
        {"tool": "unit_converter", "arguments": {"value": f"{km}", "from_unit": "km", "to_unit": "m"},
         "value": f"{m:.6f}"},
    ]
    return q, steps, f"{m:.6f}"


def build_percent_product(rng):
    a = rng.randint(1000, 99999)
    b = rng.randint(10, 999)
    prod = a * b
    pct = round(prod * 0.15, 2)
    q = (
        f"Work step by step: compute {a} * {b} using the calculator, "
        f"then compute the result * 0.15 using the calculator. "
        "What is 15 percent of the product? Report the final number."
    )
    steps = [
        {"tool": "calculator", "arguments": {"expression": f"{a} * {b}"}, "value": str(prod)},
        {"tool": "calculator", "arguments": {"expression": f"{prod} * 0.15"}, "value": f"{pct:.2f}"},
    ]
    return q, steps, f"{pct:.2f}"


def build_currency_split(rng):
    a = rng.randint(500, 50000)
    n = rng.randint(2, 9)
    cny = round(a * RATES[("EUR", "CNY")], 2)
    share = round(cny / n, 2)
    q = (
        f"Work step by step: convert {a} EUR to CNY using the currency_converter tool, "
        f"then use the calculator to divide the result by {n} (split among {n} people). "
        "Report each share in CNY."
    )
    steps = [
        {"tool": "currency_converter", "arguments": {"amount": str(a), "from_currency": "EUR", "to_currency": "CNY"},
         "value": f"{cny:.2f}"},
        {"tool": "calculator", "arguments": {"expression": f"{cny} / {n}"}, "value": f"{share:.2f}"},
    ]
    return q, steps, f"{share:.2f}"


def build(n, rng):
    builders = [build_currency_tax, build_unit_chain, build_percent_product, build_currency_split]
    rows = []
    for _ in range(n):
        fn = rng.choice(builders)
        q, steps, ans = fn(rng)
        rows.append({"query": q, "answer": ans, "steps": steps})
    return rows


def main():
    rng = random.Random(11)
    train = build(320, rng)
    test = build(100, rng)
    with open(os.path.join(OUT, "train_multitool.jsonl"), "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "test_multitool.jsonl"), "w", encoding="utf-8") as f:
        for r in test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("train:", len(train), "test:", len(test))
    print(Counter(r["steps"][0]["tool"] for r in train))
    for r in train[:3]:
        print(r["query"][:110], "->", r["answer"])


if __name__ == "__main__":
    main()
