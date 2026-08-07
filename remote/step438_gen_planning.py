"""Goal-oriented multi-tool planning tasks.

The instruction states a real-world goal (not an explicit tool sequence);
the model must decide which tools to call, in which order, and thread the
results (including parsing numbers out of tool outputs like '2230.40 EUR').
"""
import json
import os
import random

OUT = "/mnt/data/projects/chap11/agent_math/data"
os.makedirs(OUT, exist_ok=True)

RATES = {
    ("USD", "EUR"): 0.92, ("EUR", "USD"): 1.087, ("USD", "CNY"): 7.25, ("CNY", "USD"): 0.138,
    ("EUR", "CNY"): 7.88, ("CNY", "EUR"): 0.127, ("USD", "GBP"): 0.79, ("GBP", "USD"): 1.266,
}
UNITS = {
    ("miles", "km"): 1.60934, ("km", "m"): 1000.0, ("m", "cm"): 100.0,
    ("kg", "lb"): 2.20462, ("lb", "kg"): 0.453592, ("inch", "cm"): 2.54, ("cm", "inch"): 0.393701,
}


def r2(x):
    return round(x, 2)


def r6(x):
    return round(x, 6)


def build_bill_split(rng):
    n = rng.randint(2, 9)
    a = rng.randint(200, 5000)
    s = rng.choice([5, 8, 10, 12, 15, 18, 20])
    subtotal = r2(a * (1 + s / 100))
    eur = r2(subtotal * RATES[("USD", "EUR")])
    share = r2(eur / n)
    q = (
        f"A group of {n} people splits a bill of {a} USD with a {s}% service charge. "
        f"Convert the total bill to EUR, then split it equally. "
        "How much does each person pay in EUR? Work step by step with the tools."
    )
    steps = [
        {"tool": "calculator", "arguments": {"expression": f"{a} * {1 + s/100}"}, "value": f"{subtotal:.2f}"},
        {"tool": "currency_converter",
         "arguments": {"amount": f"{subtotal:.2f}", "from_currency": "USD", "to_currency": "EUR"},
         "value": f"{eur:.2f}"},
        {"tool": "calculator", "arguments": {"expression": f"{eur:.2f} / {n}"}, "value": f"{share:.2f}"},
    ]
    return q, steps, f"{share:.2f}"


def build_currency_roundtrip(rng):
    a = rng.randint(1000, 50000)
    usd = r2(a * RATES[("EUR", "USD")])
    cny = r2(usd * RATES[("USD", "CNY")])
    q = (
        f"Convert {a} EUR to USD first, then convert that amount to CNY. "
        "Report the final amount in CNY. Work step by step with the tools."
    )
    steps = [
        {"tool": "currency_converter",
         "arguments": {"amount": str(a), "from_currency": "EUR", "to_currency": "USD"},
         "value": f"{usd:.2f}"},
        {"tool": "currency_converter",
         "arguments": {"amount": f"{usd:.2f}", "from_currency": "USD", "to_currency": "CNY"},
         "value": f"{cny:.2f}"},
    ]
    return q, steps, f"{cny:.2f}"


def build_unit_quad(rng):
    a = rng.randint(1, 300)
    km = r6(a * UNITS[("miles", "km")])
    m = r6(km * UNITS[("km", "m")])
    cm = r6(m * UNITS[("m", "cm")])
    q = (
        f"Convert {a} miles to km, then to meters, then to centimeters. "
        "Report the final length in centimeters. Work step by step with the tools."
    )
    steps = [
        {"tool": "unit_converter", "arguments": {"value": str(a), "from_unit": "miles", "to_unit": "km"},
         "value": f"{km:.6f}"},
        {"tool": "unit_converter", "arguments": {"value": f"{km}", "from_unit": "km", "to_unit": "m"},
         "value": f"{m:.6f}"},
        {"tool": "unit_converter", "arguments": {"value": f"{m}", "from_unit": "m", "to_unit": "cm"},
         "value": f"{cm:.6f}"},
    ]
    return q, steps, f"{cm:.6f}"


def build_product_convert(rng):
    a, b, c, d = (rng.randint(100, 9999) for _ in range(4))
    p1 = a * b
    p2 = c * d
    total = p1 + p2
    gbp = r2(total * RATES[("USD", "GBP")])
    q = (
        f"Compute {a} * {b} and {c} * {d} with the calculator, add the two products, "
        "then convert the total from USD to GBP. "
        "Report the final amount in GBP. Work step by step with the tools."
    )
    steps = [
        {"tool": "calculator", "arguments": {"expression": f"{a} * {b}"}, "value": str(p1)},
        {"tool": "calculator", "arguments": {"expression": f"{c} * {d}"}, "value": str(p2)},
        {"tool": "calculator", "arguments": {"expression": f"{p1} + {p2}"}, "value": str(total)},
        {"tool": "currency_converter",
         "arguments": {"amount": str(total), "from_currency": "USD", "to_currency": "GBP"},
         "value": f"{gbp:.2f}"},
    ]
    return q, steps, f"{gbp:.2f}"


def build_percent_convert(rng):
    a = rng.randint(1000, 99999)
    b = rng.randint(10, 999)
    prod = a * b
    taxed = r2(prod * 1.08)
    cny = r2(taxed * RATES[("EUR", "CNY")])
    q = (
        f"Compute {a} * {b}, then add an 8% tax to the result (multiply by 1.08), "
        "then convert the taxed amount from EUR to CNY. "
        "Report the final amount in CNY. Work step by step with the tools."
    )
    steps = [
        {"tool": "calculator", "arguments": {"expression": f"{a} * {b}"}, "value": str(prod)},
        {"tool": "calculator", "arguments": {"expression": f"{prod} * 1.08"}, "value": f"{taxed:.2f}"},
        {"tool": "currency_converter",
         "arguments": {"amount": f"{taxed:.2f}", "from_currency": "EUR", "to_currency": "CNY"},
         "value": f"{cny:.2f}"},
    ]
    return q, steps, f"{cny:.2f}"


def build(n, rng):
    builders = [build_bill_split, build_currency_roundtrip, build_unit_quad,
                build_product_convert, build_percent_convert]
    rows = []
    for _ in range(n):
        fn = rng.choice(builders)
        q, steps, ans = fn(rng)
        rows.append({"query": q, "answer": ans, "steps": steps})
    return rows


def main():
    rng = random.Random(2026)
    train = build(400, rng)
    test = build(120, rng)
    for name, rows in [("train_planning.jsonl", train), ("test_planning.jsonl", test)]:
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print("train:", len(train), "test:", len(test))
    print(Counter(len(r["steps"]) for r in train))
    print(Counter(r["steps"][0]["tool"] for r in train))
    for r in train[:3]:
        print(r["query"][:120], "->", r["answer"])


if __name__ == "__main__":
    main()
