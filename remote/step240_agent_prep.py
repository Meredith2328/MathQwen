"""Generate a synthetic function-calling (BFCL-style) dataset for Qwen3-0.6B agentic RL.

12 virtual tools; each sample = user intent -> expected tool call JSON:
  {"name": "<tool>", "arguments": {...}}
"""
import json
import os
import random
import sys

OUT = "/mnt/data/projects/chap11/agent/data"
os.makedirs(OUT, exist_ok=True)
SEED = int(os.environ.get("AGENT_SEED", "42"))
OUT_NAME = os.environ.get("AGENT_OUT", "")
rng = random.Random(SEED)

TOOLS = {
    "calculator": ["expression"],
    "weather": ["city"],
    "datetime": ["timezone"],
    "unit_converter": ["value", "from_unit", "to_unit"],
    "currency_converter": ["amount", "from_currency", "to_currency"],
    "web_search": ["query"],
    "wikipedia": ["query"],
    "email_sender": ["to", "subject", "body"],
    "alarm": ["time"],
    "reminder": ["text", "time"],
    "calendar": ["title", "time"],
    "translate": ["text", "target_language"],
}


def expr():
    a, b = rng.randint(12, 999), rng.randint(12, 999)
    op = rng.choice(["+", "-", "*", "/"])
    return f"{a} {op} {b}"


CITIES = ["Shanghai", "Beijing", "Tokyo", "London", "Paris", "New York", "Singapore", "Sydney"]
TZS = ["Asia/Shanghai", "Asia/Tokyo", "Europe/London", "America/New_York", "Australia/Sydney"]
UNITS = [("miles", "kilometers"), ("kilograms", "pounds"), ("celsius", "fahrenheit"), ("meters", "feet")]
CURR = [("usd", "cny"), ("eur", "cny"), ("cny", "usd"), ("jpy", "usd")]
LANGS = ["French", "Spanish", "German", "Japanese", "Chinese"]
NAMES = ["Alice", "Bob", "Carol", "David", "Emma"]
TOPICS = ["AI", "climate change", "stock market", "Mars mission", "quantum computing"]


def make_case():
    t = rng.choice(list(TOOLS))
    if t == "calculator":
        e = expr()
        return t, f"What is {e}? Calculate it for me.", {"expression": e}
    if t == "weather":
        c = rng.choice(CITIES)
        return t, f"Check the weather in {c} tomorrow.", {"city": c}
    if t == "datetime":
        z = rng.choice(TZS)
        return t, f"What time is it right now in {z.split('/')[-1]}?", {"timezone": z}
    if t == "unit_converter":
        v = rng.randint(2, 100)
        a, b = rng.choice(UNITS)
        return t, f"Convert {v} {a} to {b}.", {"value": str(v), "from_unit": a, "to_unit": b}
    if t == "currency_converter":
        v = rng.randint(10, 5000)
        a, b = rng.choice(CURR)
        return t, f"Convert {v} {a.upper()} to {b.upper()}.", {"amount": str(v), "from_currency": a.upper(), "to_currency": b.upper()}
    if t == "web_search":
        q = rng.choice(TOPICS)
        return t, f"Search the web for the latest news about {q}.", {"query": q}
    if t == "wikipedia":
        q = rng.choice(["Isaac Newton", "Marie Curie", "Alan Turing", "Ada Lovelace", "Galileo Galilei"])
        return t, f"Summarize {q} from Wikipedia.", {"query": q}
    if t == "email_sender":
        to = rng.choice(NAMES)
        subj = rng.choice(["Meeting notes", "Project update", "Hello", "Invoice"])
        return t, f"Send an email to {to} with subject '{subj}' saying we are on track.", {"to": to, "subject": subj, "body": "We are on track."}
    if t == "alarm":
        tm = f"{rng.randint(6, 9)}:{rng.choice(['00', '15', '30', '45'])}"
        return t, f"Set an alarm for {tm} AM.", {"time": tm + " AM"}
    if t == "reminder":
        txt = rng.choice(["buy milk", "call mom", "water plants", "pay bills"])
        tm = f"{rng.randint(5, 8)} PM"
        return t, f"Remind me to {txt} at {tm}.", {"text": txt, "time": tm}
    if t == "calendar":
        title = rng.choice(["team standup", "client call", "design review", "sprint planning"])
        tm = rng.choice(["tomorrow 10 AM", "Friday 3 PM", "next Monday 2 PM"])
        return t, f"Schedule a {title} for {tm}.", {"title": title, "time": tm}
    if t == "translate":
        txt = rng.choice(["hello", "thank you", "good morning", "see you later"])
        lang = rng.choice(LANGS)
        return t, f"Translate '{txt}' into {lang}.", {"text": txt, "target_language": lang}


PROMPT_TMPL = (
    "You are a helpful assistant that can call tools. Available tools:\n"
    "{tools}\n"
    "User request: {query}\n"
    "Output ONLY a single JSON tool call in this exact format: "
    '{{"name": "<tool_name>", "arguments": {{...}}}}'
)


def tools_desc():
    lines = []
    for name, args in TOOLS.items():
        lines.append(f"- {name}: arguments {json.dumps(args)}")
    return "\n".join(lines)


def build(n):
    rows = []
    for _ in range(n):
        tool_name, q, args = make_case()
        ans = json.dumps({"name": tool_name, "arguments": args}, ensure_ascii=False)
        rows.append({
            "query": q,
            "tools": tools_desc(),
            "answer": ans,
            "tool": tool_name,
            "args": args,
        })
    return rows


train = build(400)
test = build(150)


def write(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


write(train, os.path.join(OUT, "train.jsonl"))
test_path = os.path.join(OUT, OUT_NAME if OUT_NAME else "test.jsonl")
write(test, test_path)
print("train:", len(train), "test:", len(test))
for r in test[:3]:
    print("Q:", r["query"][:80], "->", r["answer"])
