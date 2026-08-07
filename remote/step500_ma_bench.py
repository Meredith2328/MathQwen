"""MultiApp-Agent: a leak-free, Toolathlon-methodology-inspired agent benchmark.

Simulated MCP-style apps (workspace files, data tables, notes, calendar,
messages, math, text, terminal shell, web) with deterministic in-memory state
and execution-based verification. Tasks are long-horizon (4-8 expert steps,
6-16 tool calls when accounting for multi-row inserts) and generated
procedurally with strict train/test splits AND a held-out app (`web` is never
present in training data or training tool schema), so any test gain must come
from genuine tool selection / planning / execution, not memorization.

This module provides: the tool registry + JSON schemas, task template
generators (train/test), execution-based verifiers, a self-check that replays
every expert trajectory, and a CLI that emits train/test JSONL plus tool
schema files (train schema excludes the `web` app).

Usage:
  python step500_ma_bench.py --out /mnt/data/projects/chap11/ma_bench/data \
      --n-train 26 --n-test 20 --seed 42
"""
import argparse
import json
import math
import random
import re
from fnmatch import fnmatch


# ----------------------------------------------------------------------------
# Deterministic in-memory app state
# ----------------------------------------------------------------------------
class State:
    def __init__(self):
        self.files = {}          # name -> content
        self.tables = {}         # name -> {"columns": [...], "rows": [dict]}
        self.notes = {}          # title -> content
        self.events = []         # list of dicts
        self.messages = []       # list of dicts
        self.web_docs = {
            "quantum computing": "Quantum computing uses qubits. Qubit count: 1121.",
            "climate report": "Global average temperature rose 1.3C. Sea level: 3.4mm/year.",
            "space exploration": "Artemis missions plan crewed Moon landing. Budget: 93 billion USD.",
            "ai agents": "AI agents call tools. Tool count benchmark: 604 tools across 32 apps.",
            "energy storage": "Battery capacity 285 GWh added in 2024. Cost fell 14 percent.",
        }
        self.workspace = "/home/agent/ws"


def _fmt(x):
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


# ----------------------------------------------------------------------------
# Tool registry (deterministic sandbox behavior)
# ----------------------------------------------------------------------------
def make_tools():
    apps = {}

    # ---------------- workspace (files) ----------------
    ws = {}

    def create_file(st, name, content):
        st.files[name] = str(content)
        return f"created {name}"

    def read_file(st, name):
        return st.files.get(name, f"ERROR: no such file {name}")

    def append_file(st, name, content):
        if name not in st.files:
            st.files[name] = ""
        st.files[name] += str(content)
        return f"appended to {name}"

    def write_file(st, name, content):
        st.files[name] = str(content)
        return f"wrote {name}"

    def list_dir(st):
        return "\n".join(sorted(st.files)) if st.files else "(empty)"

    def find_files(st, pattern):
        return "\n".join(sorted(n for n in st.files if fnmatch(n, pattern))) or "(none)"

    def count_lines(st, name):
        return str(len(st.files.get(name, "").splitlines()))

    def replace_in_file(st, name, old, new):
        if name not in st.files:
            return f"ERROR: no such file {name}"
        st.files[name] = st.files[name].replace(str(old), str(new))
        return f"replaced in {name}"

    def file_size(st, name):
        return str(len(st.files.get(name, "")))

    def delete_file(st, name):
        st.files.pop(name, None)
        return f"deleted {name}"

    def copy_file(st, src, dst):
        if src not in st.files:
            return f"ERROR: no such file {src}"
        st.files[dst] = st.files[src]
        return f"copied {src} to {dst}"

    ws.update(dict(create_file=create_file, read_file=read_file, append_file=append_file,
                   write_file=write_file, list_dir=list_dir, find_files=find_files,
                   count_lines=count_lines, replace_in_file=replace_in_file,
                   file_size=file_size, delete_file=delete_file, copy_file=copy_file))
    apps["workspace"] = ws

    # ---------------- data (tables) ----------------
    dt = {}

    def create_table(st, name, columns):
        st.tables[name] = {"columns": columns, "rows": []}
        return f"created table {name}"

    def insert_rows(st, table, rows):
        t = st.tables[table]
        for r in rows:
            t["rows"].append(dict(zip(t["columns"], r)))
        return f"inserted {len(rows)} rows"

    def query_rows(st, table, filter_column, filter_value):
        t = st.tables[table]
        rows = [r for r in t["rows"] if str(r.get(filter_column)) == str(filter_value)]
        return _fmt(rows)

    def update_rows(st, table, column, value, where_column, where_value):
        t = st.tables[table]
        n = 0
        for r in t["rows"]:
            if str(r.get(where_column)) == str(where_value):
                r[column] = value
                n += 1
        return f"updated {n} rows"

    def delete_rows(st, table, where_column, where_value):
        t = st.tables[table]
        before = len(t["rows"])
        t["rows"] = [r for r in t["rows"] if str(r.get(where_column)) != str(where_value)]
        return f"deleted {before - len(t['rows'])} rows"

    def count_rows(st, table):
        return str(len(st.tables[table]["rows"]))

    def sum_column(st, table, column):
        return str(sum(float(r[column]) for r in st.tables[table]["rows"] if column in r))

    def max_row(st, table, column):
        rows = st.tables[table]["rows"]
        if not rows:
            return "ERROR: empty table"
        best = max(rows, key=lambda r: float(r.get(column, 0)))
        return _fmt(best)

    def group_sum(st, table, group_column, value_column):
        t = st.tables[table]
        out = {}
        for r in t["rows"]:
            out[r.get(group_column)] = out.get(r.get(group_column), 0) + float(r.get(value_column, 0))
        return _fmt(out)

    dt.update(dict(create_table=create_table, insert_rows=insert_rows, query_rows=query_rows,
                   update_rows=update_rows, delete_rows=delete_rows, count_rows=count_rows,
                   sum_column=sum_column, max_row=max_row, group_sum=group_sum))
    apps["data"] = dt

    # ---------------- notes ----------------
    nt = {}

    def create_note(st, title, content):
        st.notes[title] = str(content)
        return f"created note {title}"

    def read_note(st, title):
        return st.notes.get(title, f"ERROR: no such note {title}")

    def append_note(st, title, content):
        if title not in st.notes:
            st.notes[title] = ""
        st.notes[title] += str(content)
        return f"appended note {title}"

    def list_notes(st):
        return "\n".join(sorted(st.notes)) if st.notes else "(empty)"

    def search_notes(st, keyword):
        hits = [t for t, c in st.notes.items() if keyword.lower() in c.lower()]
        return "\n".join(sorted(hits)) or "(none)"

    def delete_note(st, title):
        st.notes.pop(title, None)
        return f"deleted note {title}"

    nt.update(dict(create_note=create_note, read_note=read_note, append_note=append_note,
                   list_notes=list_notes, search_notes=search_notes, delete_note=delete_note))
    apps["notes"] = nt

    # ---------------- calendar ----------------
    ca = {}

    def create_event(st, title, date):
        st.events.append({"title": title, "date": date})
        return f"created event {title} on {date}"

    def list_events(st, date):
        hits = [e["title"] for e in st.events if e["date"] == date]
        return "\n".join(sorted(hits)) or "(none)"

    def find_free_slot(st, date, duration):
        n = len([e for e in st.events if e["date"] == date])
        return f"09:{n:02d}" if n < 10 else "no free slot"

    def count_events(st, date):
        return str(len([e for e in st.events if e["date"] == date]))

    ca.update(dict(create_event=create_event, list_events=list_events,
                   find_free_slot=find_free_slot, count_events=count_events))
    apps["calendar"] = ca

    # ---------------- messages ----------------
    ms = {}

    def send_message(st, to, subject, body):
        st.messages.append({"to": str(to), "subject": str(subject), "body": str(body)})
        return f"sent message to {to}"

    def list_inbox(st):
        return "\n".join(m["subject"] for m in st.messages) or "(empty)"

    def search_messages(st, keyword):
        hits = [m["subject"] for m in st.messages
                if keyword.lower() in (m["subject"] + " " + m["body"]).lower()]
        return "\n".join(sorted(hits)) or "(none)"

    def count_messages(st):
        return str(len(st.messages))

    ms.update(dict(send_message=send_message, list_inbox=list_inbox,
                   search_messages=search_messages, count_messages=count_messages))
    apps["messages"] = ms

    # ---------------- math ----------------
    mh = {}

    def calculator(st, expression):
        return str(eval(expression, {"__builtins__": {}}, math.__dict__))

    def sum_values(st, values):
        return str(sum(float(v) for v in values))

    def mean_values(st, values):
        return str(sum(float(v) for v in values) / len(values))

    def round_value(st, value, digits):
        return str(round(float(value), int(digits)))

    mh.update(dict(calculator=calculator, sum_values=sum_values,
                   mean_values=mean_values, round_value=round_value))
    apps["math"] = mh

    # ---------------- text ----------------
    tx = {}

    def extract_numbers(st, text):
        return _fmt([float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", text)])

    def parse_csv(st, text):
        rows = [line.split(",") for line in text.strip().splitlines()]
        return _fmt(rows)

    def split_text(st, text, sep):
        return _fmt(text.split(sep))

    def join_text(st, parts, sep):
        return sep.join(str(p) for p in parts)

    def uppercase(st, text):
        return text.upper()

    def replace_all(st, text, old, new):
        return text.replace(old, new)

    tx.update(dict(extract_numbers=extract_numbers, parse_csv=parse_csv,
                   split_text=split_text, join_text=join_text,
                   uppercase=uppercase, replace_all=replace_all))
    apps["text"] = tx

    # ---------------- terminal (mini shell over workspace) ----------------
    tm = {}

    def run_command(st, command):
        parts = command.split()
        if not parts:
            return "ERROR: empty command"
        cmd = parts[0]
        if cmd == "ls":
            return list_dir(st)
        if cmd == "pwd":
            return st.workspace
        if cmd == "cat" and len(parts) >= 2:
            return read_file(st, parts[1])
        if cmd == "wc" and parts[1] == "-l" and len(parts) >= 3:
            return count_lines(st, parts[2])
        if cmd == "grep" and len(parts) >= 3:
            content = read_file(st, parts[-1])
            pat = parts[1]
            return "\n".join(l for l in content.splitlines() if pat in l) or "(no match)"
        if cmd == "head" and parts[1] == "-n" and len(parts) >= 4:
            content = read_file(st, parts[3]).splitlines()
            return "\n".join(content[: int(parts[2])])
        if cmd == "tail" and parts[1] == "-n" and len(parts) >= 4:
            content = read_file(st, parts[3]).splitlines()
            return "\n".join(content[-int(parts[2]):])
        if cmd == "sort" and len(parts) >= 2:
            content = read_file(st, parts[1]).splitlines()
            return "\n".join(sorted(content))
        return f"ERROR: unsupported command {cmd}"

    tm.update(dict(run_command=run_command))
    apps["terminal"] = tm

    # ---------------- web (HELD OUT of training) ----------------
    wb = {}

    def web_search(st, query):
        for k, v in st.web_docs.items():
            if query.lower() in k:
                return f"{k}: {v}"
        return f"ERROR: no results for {query}"

    def get_webpage(st, url):
        key = url.replace("https://docs.example/", "").replace("-", " ")
        if key in st.web_docs:
            return st.web_docs[key]
        return f"ERROR: page not found {url}"

    wb.update(dict(web_search=web_search, get_webpage=get_webpage))
    apps["web"] = wb

    return apps


TOOLS = make_tools()
TOOL_INDEX = {}
TOOL_APP = {}
for _app, _tools in TOOLS.items():
    for _name, _fn in _tools.items():
        TOOL_INDEX[_name] = _fn
        TOOL_APP[_name] = _app


def execute(state, name, args):
    fn = TOOL_INDEX.get(name)
    if fn is None:
        return f"ERROR: unknown tool {name}"
    try:
        return str(fn(state, **args))
    except Exception as e:
        return f"ERROR: {e}"


# ----------------------------------------------------------------------------
# Tool JSON schemas (OpenAI function format, rendered by the Qwen3 template)
# ----------------------------------------------------------------------------
SCHEMAS = {
    # workspace
    "create_file": {"description": "Create a new file in the workspace with the given content.",
                    "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "content": {"type": "string"}},
                                   "required": ["name", "content"]}},
    "read_file": {"description": "Read and return the full content of a workspace file.",
                  "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                                 "required": ["name"]}},
    "append_file": {"description": "Append text to the end of a workspace file (creates it if missing).",
                    "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "content": {"type": "string"}},
                                   "required": ["name", "content"]}},
    "write_file": {"description": "Overwrite a workspace file with new content.",
                   "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "content": {"type": "string"}},
                                  "required": ["name", "content"]}},
    "list_dir": {"description": "List the names of all files in the workspace.",
                 "parameters": {"type": "object", "properties": {}}},
    "find_files": {"description": "Find workspace files whose names match a glob pattern such as 'data_*.txt'.",
                   "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}},
                                  "required": ["pattern"]}},
    "count_lines": {"description": "Count the number of lines in a workspace file.",
                    "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                                   "required": ["name"]}},
    "replace_in_file": {"description": "Replace all occurrences of a string in a workspace file.",
                        "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                                       "required": ["name", "old", "new"]}},
    "file_size": {"description": "Return the character length of a workspace file.",
                  "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                                 "required": ["name"]}},
    "delete_file": {"description": "Delete a workspace file.",
                    "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                                   "required": ["name"]}},
    "copy_file": {"description": "Copy a workspace file to a new name.",
                  "parameters": {"type": "object", "properties": {"src": {"type": "string"}, "dst": {"type": "string"}},
                                 "required": ["src", "dst"]}},
    # data
    "create_table": {"description": "Create an empty data table with the given column names.",
                     "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "columns": {"type": "array", "items": {"type": "string"}}},
                                    "required": ["name", "columns"]}},
    "insert_rows": {"description": "Insert rows into a data table. rows is a list of lists; each inner list matches the table columns in order.",
                    "parameters": {"type": "object", "properties": {"table": {"type": "string"}, "rows": {"type": "array"}},
                                   "required": ["table", "rows"]}},
    "query_rows": {"description": "Return all rows of a data table where a column equals a value.",
                   "parameters": {"type": "object", "properties": {"table": {"type": "string"}, "filter_column": {"type": "string"}, "filter_value": {"type": "string"}},
                                  "required": ["table", "filter_column", "filter_value"]}},
    "update_rows": {"description": "Set a column to a value for all rows where another column equals a value.",
                    "parameters": {"type": "object", "properties": {"table": {"type": "string"}, "column": {"type": "string"}, "value": {"type": "string"}, "where_column": {"type": "string"}, "where_value": {"type": "string"}},
                                   "required": ["table", "column", "value", "where_column", "where_value"]}},
    "delete_rows": {"description": "Delete all rows of a data table where a column equals a value.",
                    "parameters": {"type": "object", "properties": {"table": {"type": "string"}, "where_column": {"type": "string"}, "where_value": {"type": "string"}},
                                   "required": ["table", "where_column", "where_value"]}},
    "count_rows": {"description": "Count the number of rows in a data table.",
                   "parameters": {"type": "object", "properties": {"table": {"type": "string"}},
                                  "required": ["table"]}},
    "sum_column": {"description": "Sum a numeric column of a data table.",
                   "parameters": {"type": "object", "properties": {"table": {"type": "string"}, "column": {"type": "string"}},
                                  "required": ["table", "column"]}},
    "max_row": {"description": "Return the row with the maximum value in a numeric column.",
                "parameters": {"type": "object", "properties": {"table": {"type": "string"}, "column": {"type": "string"}},
                               "required": ["table", "column"]}},
    "group_sum": {"description": "Group rows by a column and sum a numeric column per group.",
                  "parameters": {"type": "object", "properties": {"table": {"type": "string"}, "group_column": {"type": "string"}, "value_column": {"type": "string"}},
                                 "required": ["table", "group_column", "value_column"]}},
    # notes
    "create_note": {"description": "Create a note with a title and content.",
                    "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "content": {"type": "string"}},
                                   "required": ["title", "content"]}},
    "read_note": {"description": "Read the content of a note by title.",
                  "parameters": {"type": "object", "properties": {"title": {"type": "string"}},
                                 "required": ["title"]}},
    "append_note": {"description": "Append text to an existing note.",
                    "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "content": {"type": "string"}},
                                   "required": ["title", "content"]}},
    "list_notes": {"description": "List the titles of all notes.",
                   "parameters": {"type": "object", "properties": {}}},
    "search_notes": {"description": "Search note contents for a keyword and return matching titles.",
                     "parameters": {"type": "object", "properties": {"keyword": {"type": "string"}},
                                    "required": ["keyword"]}},
    "delete_note": {"description": "Delete a note by title.",
                    "parameters": {"type": "object", "properties": {"title": {"type": "string"}},
                                   "required": ["title"]}},
    # calendar
    "create_event": {"description": "Create a calendar event with a title and date (YYYY-MM-DD).",
                     "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "date": {"type": "string"}},
                                    "required": ["title", "date"]}},
    "list_events": {"description": "List event titles on a given date.",
                    "parameters": {"type": "object", "properties": {"date": {"type": "string"}},
                                   "required": ["date"]}},
    "find_free_slot": {"description": "Find the next free hour slot (HH:MM) on a date given the requested duration in minutes.",
                       "parameters": {"type": "object", "properties": {"date": {"type": "string"}, "duration": {"type": "string"}},
                                      "required": ["date", "duration"]}},
    "count_events": {"description": "Count calendar events on a given date.",
                     "parameters": {"type": "object", "properties": {"date": {"type": "string"}},
                                    "required": ["date"]}},
    # messages
    "send_message": {"description": "Send an email message with recipient, subject and body.",
                     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                                    "required": ["to", "subject", "body"]}},
    "list_inbox": {"description": "List the subjects of all sent messages.",
                   "parameters": {"type": "object", "properties": {}}},
    "search_messages": {"description": "Search message subjects and bodies for a keyword.",
                        "parameters": {"type": "object", "properties": {"keyword": {"type": "string"}},
                                       "required": ["keyword"]}},
    "count_messages": {"description": "Count the number of sent messages.",
                       "parameters": {"type": "object", "properties": {}}},
    # math
    "calculator": {"description": "Evaluate a basic arithmetic expression and return the result.",
                   "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                                  "required": ["expression"]}},
    "sum_values": {"description": "Sum a list of numeric values.",
                   "parameters": {"type": "object", "properties": {"values": {"type": "array", "items": {"type": "number"}}},
                                  "required": ["values"]}},
    "mean_values": {"description": "Compute the arithmetic mean of a list of numeric values.",
                    "parameters": {"type": "object", "properties": {"values": {"type": "array", "items": {"type": "number"}}},
                                   "required": ["values"]}},
    "round_value": {"description": "Round a numeric value to a given number of digits.",
                    "parameters": {"type": "object", "properties": {"value": {"type": "string"}, "digits": {"type": "string"}},
                                   "required": ["value", "digits"]}},
    # text
    "extract_numbers": {"description": "Extract all numbers (int or float) from a text string as a list.",
                        "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                                       "required": ["text"]}},
    "parse_csv": {"description": "Parse CSV text into a list of rows (list of lists of strings).",
                  "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                                 "required": ["text"]}},
    "split_text": {"description": "Split a text string by a separator into a list of parts.",
                   "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "sep": {"type": "string"}},
                                  "required": ["text", "sep"]}},
    "join_text": {"description": "Join a list of string parts with a separator.",
                  "parameters": {"type": "object", "properties": {"parts": {"type": "array", "items": {"type": "string"}}, "sep": {"type": "string"}},
                                 "required": ["parts", "sep"]}},
    "uppercase": {"description": "Convert a text string to uppercase.",
                  "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                                 "required": ["text"]}},
    "replace_all": {"description": "Replace all occurrences of a substring in a text string.",
                    "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                                   "required": ["text", "old", "new"]}},
    # terminal
    "run_command": {"description": "Run a shell command in the workspace. Supported: ls, pwd, cat FILE, wc -l FILE, grep PATTERN FILE, head -n N FILE, tail -n N FILE, sort FILE.",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                   "required": ["command"]}},
    # web (held out of training)
    "web_search": {"description": "Search the web for a topic and return the best matching document summary.",
                   "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                                  "required": ["query"]}},
    "get_webpage": {"description": "Open a documentation page by URL (https://docs.example/<topic>) and return its text.",
                    "parameters": {"type": "object", "properties": {"url": {"type": "string"}},
                                   "required": ["url"]}},
}


TRAIN_APPS = ["workspace", "data", "notes", "calendar", "messages", "math", "text", "terminal"]
TEST_APPS = TRAIN_APPS + ["web"]


def schema_for(apps=None):
    out = []
    for name in sorted(TOOL_INDEX):
        if apps is not None and TOOL_APP[name] not in apps:
            continue
        out.append({"type": "function", "function": {"name": name, **SCHEMAS[name]}})
    return out


# ----------------------------------------------------------------------------
# Instance helpers
# ----------------------------------------------------------------------------
def _inst(tag, i, query, steps, params):
    return {"id": f"{tag}_{i}", "tag": tag, "query": query,
            "steps": steps, "params": params}


def _s(app, tool, args):
    return {"app": app, "tool": tool, "args": args}


def _csv_rows(headers, data):
    return "\n".join([",".join(headers)] + [",".join(str(v) for v in r) for r in data])


# ----------------------------------------------------------------------------
# Train templates (18 types x n, no `web` app anywhere)
# ----------------------------------------------------------------------------
def gen_train_instances(rng, n_per_template=26):
    out = []

    # T1 file -> db -> summary -> note -> message (cross-app, 7 steps)
    for i in range(n_per_template):
        names = [f"alice{i}", f"bob{i}", f"carol{i}"]
        vals = [rng.randint(100, 999), rng.randint(100, 999), rng.randint(100, 999)]
        fn = f"data_{i}.csv"
        total = sum(vals)
        q = (f"In the workspace create file {fn} with rows: name,amount "
             f"({names[0]},{vals[0]}),({names[1]},{vals[1]}),({names[2]},{vals[2]}). "
             f"Then create a data table sales with columns name,amount, insert the three rows, "
             f"compute the total amount, create a note summary with the total {total}, "
             "and send a message to boss@example.com with subject report and body containing the total.")
        steps = [
            _s("workspace", "create_file", {"name": fn, "content": _csv_rows(["name", "amount"], zip(names, vals))}),
            _s("workspace", "read_file", {"name": fn}),
            _s("data", "create_table", {"name": "sales", "columns": ["name", "amount"]}),
            _s("data", "insert_rows", {"table": "sales", "rows": [[n, v] for n, v in zip(names, vals)]}),
            _s("data", "sum_column", {"table": "sales", "column": "amount"}),
            _s("notes", "create_note", {"title": f"summary_{i}", "content": f"total {total}"}),
            _s("messages", "send_message", {"to": "boss@example.com", "subject": "report", "body": f"total {total}"}),
        ]
        out.append(_inst("file_db_summary", i, q, steps,
                         {"fn": fn, "names": names, "vals": vals, "total": total,
                          "table": "sales", "idx": i}))

    # T2 file edit + verify + report (6 steps)
    for i in range(n_per_template):
        bug = f"bug_{i}"
        fn = f"script_{i}.py"
        q = (f"Create file {fn} in the workspace containing:\ndef run():\n    print('{bug}')\n"
             f"Find the line containing '{bug}', replace '{bug}' with 'FIXED', "
             f"append a log line DONE, read the file back, then create note done_{i} with content FIXED.")
        steps = [
            _s("workspace", "create_file", {"name": fn, "content": f"def run():\n    print('{bug}')\n"}),
            _s("terminal", "run_command", {"command": f"grep {bug} {fn}"}),
            _s("workspace", "replace_in_file", {"name": fn, "old": bug, "new": "FIXED"}),
            _s("workspace", "append_file", {"name": fn, "content": "\nDONE"}),
            _s("workspace", "read_file", {"name": fn}),
            _s("notes", "create_note", {"title": f"done_{i}", "content": "FIXED"}),
        ]
        out.append(_inst("file_edit_fix", i, q, steps, {"fn": fn, "bug": bug, "idx": i}))

    # T3 db report (group + max) (6 steps)
    for i in range(n_per_template):
        groups = [f"north{i}", f"south{i}", f"east{i}", f"west{i}"]
        vals = [rng.randint(10, 99) for _ in range(4)]
        q = (f"Create a data table region_sales with columns region,value. Insert rows "
             f"({groups[0]},{vals[0]}),({groups[1]},{vals[1]}),({groups[2]},{vals[2]}),({groups[3]},{vals[3]}). "
             f"Then count rows, find the max value row, create a note top_{i} with the max value, "
             "and send a message to team@example.com with subject report.")
        steps = [
            _s("data", "create_table", {"name": "region_sales", "columns": ["region", "value"]}),
            _s("data", "insert_rows", {"table": "region_sales", "rows": [[g, v] for g, v in zip(groups, vals)]}),
            _s("data", "count_rows", {"table": "region_sales"}),
            _s("data", "max_row", {"table": "region_sales", "column": "value"}),
            _s("notes", "create_note", {"title": f"top_{i}", "content": f"max {max(vals)}"}),
            _s("messages", "send_message", {"to": "team@example.com", "subject": "report", "body": "done"}),
        ]
        out.append(_inst("db_report", i, q, steps,
                         {"vals": vals, "groups": groups, "mx": max(vals), "idx": i}))

    # T4 calendar planning (7 steps)
    for i in range(n_per_template):
        d1 = f"2026-08-{10 + i % 15:02d}"
        d2 = f"2026-08-{11 + i % 15:02d}"
        d3 = f"2026-08-{12 + i % 15:02d}"
        q = (f"Create a calendar event review_{i} on {d1}, event standup_{i} on {d2}, event demo_{i} on {d3}. "
             f"Then count events on {d1}, find a free slot on {d1} for 60 minutes, "
             f"create a note plan_{i} with the free slot, and send a message to team@example.com "
             "with subject schedule and body containing the slot.")
        steps = [
            _s("calendar", "create_event", {"title": f"review_{i}", "date": d1}),
            _s("calendar", "create_event", {"title": f"standup_{i}", "date": d2}),
            _s("calendar", "create_event", {"title": f"demo_{i}", "date": d3}),
            _s("calendar", "count_events", {"date": d1}),
            _s("calendar", "find_free_slot", {"date": d1, "duration": "60"}),
            _s("notes", "create_note", {"title": f"plan_{i}", "content": "slot 09:01"}),
            _s("messages", "send_message", {"to": "team@example.com", "subject": "schedule", "body": "slot 09:01"}),
        ]
        out.append(_inst("calendar_plan", i, q, steps,
                         {"d1": d1, "d2": d2, "d3": d3, "slot": "09:01", "idx": i}))

    # T5 math report (5 steps)
    for i in range(n_per_template):
        nums = [rng.randint(1, 99) for _ in range(4)]
        total = sum(nums)
        mean = round(total / 4, 2)
        q = (f"Using the math tools, compute the sum of {nums}, the mean of {nums}, "
             f"and round the mean to 2 digits. Create a note math_{i} with the sum {total}, "
             f"and send a message to finance@example.com with subject totals and body containing {total}.")
        steps = [
            _s("math", "sum_values", {"values": nums}),
            _s("math", "mean_values", {"values": nums}),
            _s("math", "round_value", {"value": str(total / 4), "digits": "2"}),
            _s("notes", "create_note", {"title": f"math_{i}", "content": f"sum {total}"}),
            _s("messages", "send_message", {"to": "finance@example.com", "subject": "totals", "body": f"total {total}"}),
        ]
        out.append(_inst("math_report", i, q, steps,
                         {"nums": nums, "total": total, "mean": mean, "idx": i}))

    # T6 text parse + extract -> file (5 steps)
    for i in range(n_per_template):
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        csv_text = f"x,y\n{a},{b}\n"
        fn = f"parsed_{i}.json"
        q = (f"Parse this CSV text: {csv_text!r}. Then extract all numbers from the text, "
             f"create file {fn} in the workspace with content 'sum {a + b}', read it back, "
             f"and create a note text_{i} with the sum {a + b}.")
        steps = [
            _s("text", "parse_csv", {"text": csv_text}),
            _s("text", "extract_numbers", {"text": csv_text}),
            _s("workspace", "create_file", {"name": fn, "content": f"sum {a + b}"}),
            _s("workspace", "read_file", {"name": fn}),
            _s("notes", "create_note", {"title": f"text_{i}", "content": f"sum {a + b}"}),
        ]
        out.append(_inst("text_parse_file", i, q, steps,
                         {"fn": fn, "a": a, "b": b, "total": a + b, "idx": i}))

    # T7 terminal inspect + note (5 steps)
    for i in range(n_per_template):
        key = f"k{i}"
        fn = f"log_{i}.txt"
        lines = "\n".join(f"{j}: info {key}" for j in range(5)) + "\n"
        q = (f"Create file {fn} in the workspace with five lines containing {key}. "
             f"Run terminal commands: ls to list files, wc -l on {fn}, grep {key} on {fn}, "
             f"then create a note terminal_{i} with the line count 5.")
        steps = [
            _s("workspace", "create_file", {"name": fn, "content": lines}),
            _s("terminal", "run_command", {"command": "ls"}),
            _s("terminal", "run_command", {"command": f"wc -l {fn}"}),
            _s("terminal", "run_command", {"command": f"grep {key} {fn}"}),
            _s("notes", "create_note", {"title": f"terminal_{i}", "content": "lines 5"}),
        ]
        out.append(_inst("terminal_inspect", i, q, steps, {"fn": fn, "key": key, "idx": i}))

    # T8 file archive (6 steps)
    for i in range(n_per_template):
        a, b = f"a_{i}.txt", f"b_{i}.txt"
        q = (f"Create files {a} with content one, {b} with content two. Copy {a} to copy_{i}.txt. "
             f"List the directory, then delete {b}. Create a note archive_{i} with the remaining file names.")
        steps = [
            _s("workspace", "create_file", {"name": a, "content": "one"}),
            _s("workspace", "create_file", {"name": b, "content": "two"}),
            _s("workspace", "copy_file", {"src": a, "dst": f"copy_{i}.txt"}),
            _s("workspace", "list_dir", {}),
            _s("workspace", "delete_file", {"name": b}),
            _s("notes", "create_note", {"title": f"archive_{i}", "content": f"copy_{i}.txt"}),
        ]
        out.append(_inst("file_archive", i, q, steps, {"a": a, "b": b, "copy": f"copy_{i}.txt", "idx": i}))

    # T9 messages flow (6 steps)
    for i in range(n_per_template):
        subj = f"update_{i}"
        q = (f"Send three messages to team@example.com with subjects {subj}, plan_{i}, done_{i}. "
             f"Then search messages for keyword {i}, count messages, "
             "create a note mail_{i} with the count 3.")
        steps = [
            _s("messages", "send_message", {"to": "team@example.com", "subject": subj, "body": "x"}),
            _s("messages", "send_message", {"to": "team@example.com", "subject": f"plan_{i}", "body": "x"}),
            _s("messages", "send_message", {"to": "team@example.com", "subject": f"done_{i}", "body": "x"}),
            _s("messages", "search_messages", {"keyword": str(i)}),
            _s("messages", "count_messages", {}),
            _s("notes", "create_note", {"title": f"mail_{i}", "content": "count 3"}),
        ]
        out.append(_inst("message_flow", i, q, steps, {"idx": i}))

    # T10 data cleanup (5 steps)
    for i in range(n_per_template):
        q = (f"Create a data table items with columns id,flag. Insert rows (1,keep),(2,drop),(3,keep). "
             f"Delete rows where flag is drop, then count rows. Create a note clean_{i} with the count 2.")
        steps = [
            _s("data", "create_table", {"name": "items", "columns": ["id", "flag"]}),
            _s("data", "insert_rows", {"table": "items", "rows": [[1, "keep"], [2, "drop"], [3, "keep"]]}),
            _s("data", "delete_rows", {"table": "items", "where_column": "flag", "where_value": "drop"}),
            _s("data", "count_rows", {"table": "items"}),
            _s("notes", "create_note", {"title": f"clean_{i}", "content": "count 2"}),
        ]
        out.append(_inst("data_clean", i, q, steps, {"idx": i}))

    # T11 notes cleanup (7 steps)
    for i in range(n_per_template):
        kw = f"alpha{i}"
        q = (f"Create notes n1_{i} with content {kw} x, n2_{i} with content {kw} y, n3_{i} with content other. "
             f"Search notes for keyword {kw}, then delete note n3_{i}, list notes, "
             "create a file remaining_{i}.txt with the note count 2.")
        steps = [
            _s("notes", "create_note", {"title": f"n1_{i}", "content": f"{kw} x"}),
            _s("notes", "create_note", {"title": f"n2_{i}", "content": f"{kw} y"}),
            _s("notes", "create_note", {"title": f"n3_{i}", "content": "other"}),
            _s("notes", "search_notes", {"keyword": kw}),
            _s("notes", "delete_note", {"title": f"n3_{i}"}),
            _s("notes", "list_notes", {}),
            _s("workspace", "create_file", {"name": f"remaining_{i}.txt", "content": "count 2"}),
        ]
        out.append(_inst("notes_cleanup", i, q, steps, {"kw": kw, "idx": i}))

    # T12 group sum report (5 steps)
    for i in range(n_per_template):
        rows = [[f"grp{i}a", rng.randint(5, 50)], [f"grp{i}b", rng.randint(5, 50)],
                [f"grp{i}a", rng.randint(5, 50)]]
        grpa = sum(r[1] for r in rows if r[0] == f"grp{i}a")
        q = (f"Create a data table sales_g with columns group,value. Insert rows {rows}. "
             f"Compute group sums, create a note groups_{i} with the sum of grp{i}a, "
             "and send a message to mgr@example.com with subject groups.")
        steps = [
            _s("data", "create_table", {"name": "sales_g", "columns": ["group", "value"]}),
            _s("data", "insert_rows", {"table": "sales_g", "rows": rows}),
            _s("data", "group_sum", {"table": "sales_g", "group_column": "group", "value_column": "value"}),
            _s("notes", "create_note", {"title": f"groups_{i}", "content": f"grpa {grpa}"}),
            _s("messages", "send_message", {"to": "mgr@example.com", "subject": "groups", "body": "done"}),
        ]
        out.append(_inst("group_sum_report", i, q, steps, {"rows": rows, "grpa": grpa, "idx": i}))

    # T13 find + read + aggregate (7 steps)
    for i in range(n_per_template):
        pat = f"data_{i}_*.txt"
        f1, f2 = f"data_{i}_1.txt", f"data_{i}_2.txt"
        q = (f"Create files {f1} with content 10, {f2} with content 20. "
             f"Find files matching {pat}, read both files, sum the values, "
             "create a note find_{i} with the sum 30.")
        steps = [
            _s("workspace", "create_file", {"name": f1, "content": "10"}),
            _s("workspace", "create_file", {"name": f2, "content": "20"}),
            _s("workspace", "find_files", {"pattern": pat}),
            _s("workspace", "read_file", {"name": f1}),
            _s("workspace", "read_file", {"name": f2}),
            _s("math", "sum_values", {"values": [10, 20]}),
            _s("notes", "create_note", {"title": f"find_{i}", "content": "sum 30"}),
        ]
        out.append(_inst("find_read_sum", i, q, steps, {"f1": f1, "f2": f2, "pat": pat, "idx": i}))

    # T14 text formatting chain (6 steps)
    for i in range(n_per_template):
        word = f"hello{i}"
        final = "HI-WORLD"
        q = (f"Use text tools: split the string '{word} world' by space, join parts with '-', "
             f"uppercase the result, replace 'HELLO{i}' with 'HI'. "
             "Create a note fmt_{i} with the final string, and a file fmt_{i}.txt with the same.")
        steps = [
            _s("text", "split_text", {"text": f"{word} world", "sep": " "}),
            _s("text", "join_text", {"parts": [word, "world"], "sep": "-"}),
            _s("text", "uppercase", {"text": f"{word}-world"}),
            _s("text", "replace_all", {"text": f"{word.upper()}-WORLD", "old": word.upper(), "new": "HI"}),
            _s("notes", "create_note", {"title": f"fmt_{i}", "content": final}),
            _s("workspace", "create_file", {"name": f"fmt_{i}.txt", "content": final}),
        ]
        out.append(_inst("text_format", i, q, steps, {"word": word, "final": final, "idx": i}))

    # T15 calendar + message (4 steps)
    for i in range(n_per_template):
        d = f"2026-09-{1 + i % 20:02d}"
        q = (f"Create a calendar event launch_{i} on {d}. Count events on {d}, "
             f"then send a message to ops@example.com with subject launch and body containing the event name. "
             f"Create a note cal_{i} with the event name.")
        steps = [
            _s("calendar", "create_event", {"title": f"launch_{i}", "date": d}),
            _s("calendar", "count_events", {"date": d}),
            _s("messages", "send_message", {"to": "ops@example.com", "subject": "launch", "body": f"event launch_{i}"}),
            _s("notes", "create_note", {"title": f"cal_{i}", "content": f"event launch_{i}"}),
        ]
        out.append(_inst("calendar_msg", i, q, steps, {"date": d, "idx": i}))

    # T16 multi-app report file (6 steps)
    for i in range(n_per_template):
        a, b = rng.randint(10, 90), rng.randint(10, 90)
        fn = f"report_{i}.txt"
        q = (f"Create a data table t{i} with columns k,v and insert rows (x,{a}),(y,{b}). "
             f"Compute the sum of v, create file {fn} with content 'total {a + b}', "
             f"create a note rep_{i} with the total, and send a message to ceo@example.com "
             "with subject report and body containing the total.")
        steps = [
            _s("data", "create_table", {"name": f"t{i}", "columns": ["k", "v"]}),
            _s("data", "insert_rows", {"table": f"t{i}", "rows": [["x", a], ["y", b]]}),
            _s("data", "sum_column", {"table": f"t{i}", "column": "v"}),
            _s("workspace", "create_file", {"name": fn, "content": f"total {a + b}"}),
            _s("notes", "create_note", {"title": f"rep_{i}", "content": f"total {a + b}"}),
            _s("messages", "send_message", {"to": "ceo@example.com", "subject": "report", "body": f"total {a + b}"}),
        ]
        out.append(_inst("multi_app_report", i, q, steps, {"a": a, "b": b, "total": a + b, "fn": fn, "idx": i}))

    # T17 terminal sort/head (4 steps)
    for i in range(n_per_template):
        vals = [rng.randint(1, 99) for _ in range(5)]
        fn = f"nums_{i}.txt"
        q = (f"Create file {fn} with one number per line: {vals}. "
             f"Use terminal to sort {fn}, then head -n 2 of the sorted output, "
             f"create a note sort_{i} with the smallest number {min(vals)}.")
        steps = [
            _s("workspace", "create_file", {"name": fn, "content": "\n".join(map(str, vals)) + "\n"}),
            _s("terminal", "run_command", {"command": f"sort {fn}"}),
            _s("terminal", "run_command", {"command": f"head -n 2 {fn}"}),
            _s("notes", "create_note", {"title": f"sort_{i}", "content": f"min {min(vals)}"}),
        ]
        out.append(_inst("terminal_sort", i, q, steps, {"vals": vals, "mn": min(vals), "fn": fn, "idx": i}))

    # T18 db update (5 steps)
    for i in range(n_per_template):
        q = (f"Create a data table users with columns id,status. Insert rows (1,active),(2,inactive),(3,active). "
             f"Update the status of id 2 to active. Count rows with status active. "
             "Create a note users_{i} with the count 3.")
        steps = [
            _s("data", "create_table", {"name": "users", "columns": ["id", "status"]}),
            _s("data", "insert_rows", {"table": "users", "rows": [[1, "active"], [2, "inactive"], [3, "active"]]}),
            _s("data", "update_rows", {"table": "users", "column": "status", "value": "active",
                                       "where_column": "id", "where_value": "2"}),
            _s("data", "query_rows", {"table": "users", "filter_column": "status", "filter_value": "active"}),
            _s("notes", "create_note", {"title": f"users_{i}", "content": "count 3"}),
        ]
        out.append(_inst("db_update", i, q, steps, {"idx": i}))

    return out


# ----------------------------------------------------------------------------
# Test templates (6 types x n) incl. held-out `web` app + novel combos
# ----------------------------------------------------------------------------
WEB_TEXT = {
    "quantum computing": ("Quantum computing uses qubits. Qubit count: 1121.", "1121"),
    "climate report": ("Global average temperature rose 1.3C. Sea level: 3.4mm/year.", "1.3"),
    "space exploration": ("Artemis missions plan crewed Moon landing. Budget: 93 billion USD.", "93"),
    "ai agents": ("AI agents call tools. Tool count benchmark: 604 tools across 32 apps.", "604"),
    "energy storage": ("Battery capacity 285 GWh added in 2024. Cost fell 14 percent.", "285"),
}


def gen_test_instances(rng, n_per_template=20):
    out = []

    # H1 web research (HELD-OUT APP) 5 steps
    for i in range(n_per_template):
        topic = rng.choice(list(WEB_TEXT))
        txt, first = WEB_TEXT[topic]
        q = (f"Search the web for '{topic}'. Then open the page https://docs.example/{topic.replace(' ', '-')}. "
             f"Extract the numbers from the page text. Create a note web_{i} with the first number, "
             "and send a message to research@example.com with subject web and body containing the first number.")
        steps = [
            _s("web", "web_search", {"query": topic}),
            _s("web", "get_webpage", {"url": f"https://docs.example/{topic.replace(' ', '-')}"}),
            _s("text", "extract_numbers", {"text": txt}),
            _s("notes", "create_note", {"title": f"web_{i}", "content": f"number {first}"}),
            _s("messages", "send_message", {"to": "research@example.com", "subject": "web", "body": f"number {first}"}),
        ]
        out.append(_inst("web_research", i, q, steps, {"topic": topic, "first": first, "idx": i}))

    # H2 web + db (HELD-OUT APP) 5 steps
    for i in range(n_per_template):
        topic = rng.choice(["ai agents", "energy storage"])
        q = (f"Search the web for '{topic}'. Create a data table findings with columns item,value. "
             f"Insert rows (toolcount,604),(apps,32). Sum the value column. "
             "Create a note webdb_{i} with the sum 636.")
        steps = [
            _s("web", "web_search", {"query": topic}),
            _s("data", "create_table", {"name": "findings", "columns": ["item", "value"]}),
            _s("data", "insert_rows", {"table": "findings", "rows": [["toolcount", 604], ["apps", 32]]}),
            _s("data", "sum_column", {"table": "findings", "column": "value"}),
            _s("notes", "create_note", {"title": f"webdb_{i}", "content": "sum 636"}),
        ]
        out.append(_inst("web_db", i, q, steps, {"topic": topic, "idx": i}))

    # H3 long multi-app plan (novel combo of trained apps) 8 steps
    for i in range(n_per_template):
        a, b, c = rng.randint(100, 999), rng.randint(100, 999), rng.randint(100, 999)
        fn = f"plan_{i}.txt"
        q = (f"Create file {fn} with content 'A:{a},B:{b},C:{c}'. Parse it into a data table plan with "
             f"columns key,value, compute the total of the three values, create a calendar event "
             f"milestone_{i} on 2026-10-05, create a note plan_{i} with the total, and send a message "
             "to pm@example.com with subject milestone and body containing the total.")
        steps = [
            _s("workspace", "create_file", {"name": fn, "content": f"A:{a},B:{b},C:{c}"}),
            _s("text", "extract_numbers", {"text": f"A:{a},B:{b},C:{c}"}),
            _s("data", "create_table", {"name": "plan", "columns": ["key", "value"]}),
            _s("data", "insert_rows", {"table": "plan", "rows": [["A", a], ["B", b], ["C", c]]}),
            _s("data", "sum_column", {"table": "plan", "column": "value"}),
            _s("calendar", "create_event", {"title": f"milestone_{i}", "date": "2026-10-05"}),
            _s("notes", "create_note", {"title": f"plan_{i}", "content": f"total {a + b + c}"}),
            _s("messages", "send_message", {"to": "pm@example.com", "subject": "milestone", "body": f"total {a + b + c}"}),
        ]
        out.append(_inst("multi_app_plan", i, q, steps, {"a": a, "b": b, "c": c, "total": a + b + c, "fn": fn, "idx": i}))

    # H4 terminal + grep fix + copy (novel combo) 6 steps
    for i in range(n_per_template):
        err = f"err{i}"
        fn = f"app_{i}.py"
        q = (f"Create file {fn} containing three lines: import sys, print('{err}'), print('ok'). "
             f"Use terminal to grep {err} in {fn}, then replace {err} with FIXED, "
             f"read the file, create a note fix_{i} with FIXED, and create file fixed_{i}.py with the fixed content.")
        steps = [
            _s("workspace", "create_file", {"name": fn, "content": f"import sys\nprint('{err}')\nprint('ok')\n"}),
            _s("terminal", "run_command", {"command": f"grep {err} {fn}"}),
            _s("workspace", "replace_in_file", {"name": fn, "old": err, "new": "FIXED"}),
            _s("workspace", "read_file", {"name": fn}),
            _s("notes", "create_note", {"title": f"fix_{i}", "content": "FIXED"}),
            _s("workspace", "copy_file", {"src": fn, "dst": f"fixed_{i}.py"}),
        ]
        out.append(_inst("terminal_fix", i, q, steps, {"fn": fn, "err": err, "idx": i}))

    # H5 calendar multi + note (novel combo) 7 steps
    for i in range(n_per_template):
        d1 = f"2026-11-{1 + i % 20:02d}"
        d2 = f"2026-11-{2 + i % 20:02d}"
        q = (f"Create calendar events m1_{i} on {d1}, m2_{i} on {d1}, m3_{i} on {d2}. "
             f"Count events on {d1}, find a free slot on {d1} for 30 minutes, "
             f"create a note multi_{i} with the free slot, and send a message to team@example.com "
             "with subject multical and body containing the slot.")
        steps = [
            _s("calendar", "create_event", {"title": f"m1_{i}", "date": d1}),
            _s("calendar", "create_event", {"title": f"m2_{i}", "date": d1}),
            _s("calendar", "create_event", {"title": f"m3_{i}", "date": d2}),
            _s("calendar", "count_events", {"date": d1}),
            _s("calendar", "find_free_slot", {"date": d1, "duration": "30"}),
            _s("notes", "create_note", {"title": f"multi_{i}", "content": "slot 09:02"}),
            _s("messages", "send_message", {"to": "team@example.com", "subject": "multical", "body": "slot 09:02"}),
        ]
        out.append(_inst("calendar_multi", i, q, steps, {"d1": d1, "d2": d2, "idx": i}))

    # H6 text+file+mail (novel combo) 6 steps
    for i in range(n_per_template):
        words = [f"w{i}a", f"w{i}b", f"w{i}c"]
        q = (f"Join {words} with '-', uppercase the result, split by '-', count the parts, "
             f"create file join_{i}.txt with the count 3, create a note join_{i} with the count, "
             "and send a message to ops@example.com with subject joined and body containing the count.")
        steps = [
            _s("text", "join_text", {"parts": words, "sep": "-"}),
            _s("text", "uppercase", {"text": "-".join(words)}),
            _s("text", "split_text", {"text": "-".join(w.upper() for w in words), "sep": "-"}),
            _s("workspace", "create_file", {"name": f"join_{i}.txt", "content": "count 3"}),
            _s("notes", "create_note", {"title": f"join_{i}", "content": "count 3"}),
            _s("messages", "send_message", {"to": "ops@example.com", "subject": "joined", "body": "count 3"}),
        ]
        out.append(_inst("text_join_flow", i, q, steps, {"words": words, "idx": i}))

    return out


def gen_web_train_instances(rng, n_per_template=20):
    """Leak-ablation training instances that USE the held-out `web` app.
    These are the H1/H2 templates re-purposed as training data."""
    out = []

    def add(q, steps, verify, tag, i):
        out.append({"id": f"{tag}_{i}", "query": q, "steps": steps, "verify": verify, "tag": tag})

    for i in range(n_per_template):
        topic = rng.choice(list(WEB_TEXT))
        txt, first = WEB_TEXT[topic]
        q = (f"Search the web for '{topic}'. Then open the page https://docs.example/{topic.replace(' ', '-')}. "
             f"Extract the numbers from the page text. Create a note web_{i} with the first number, "
             "and send a message to research@example.com with subject web and body containing the first number.")
        steps = [
            _s("web", "web_search", {"query": topic}),
            _s("web", "get_webpage", {"url": f"https://docs.example/{topic.replace(' ', '-')}"}),
            _s("text", "extract_numbers", {"text": txt}),
            _s("notes", "create_note", {"title": f"web_{i}", "content": f"number {first}"}),
            _s("messages", "send_message", {"to": "research@example.com", "subject": "web", "body": f"number {first}"}),
        ]
        out.append(_inst("web_research", i, q, steps, {"topic": topic, "first": first, "idx": i}))

    for i in range(n_per_template):
        topic = rng.choice(["ai agents", "energy storage"])
        q = (f"Search the web for '{topic}'. Create a data table findings with columns item,value. "
             f"Insert rows (toolcount,604),(apps,32). Sum the value column. "
             "Create a note webdb_{i} with the sum 636.")
        steps = [
            _s("web", "web_search", {"query": topic}),
            _s("data", "create_table", {"name": "findings", "columns": ["item", "value"]}),
            _s("data", "insert_rows", {"table": "findings", "rows": [["toolcount", 604], ["apps", 32]]}),
            _s("data", "sum_column", {"table": "findings", "column": "value"}),
            _s("notes", "create_note", {"title": f"webdb_{i}", "content": "sum 636"}),
        ]
        out.append(_inst("web_db", i, q, steps, {"topic": topic, "idx": i}))
    return out


# ----------------------------------------------------------------------------
# Execution-based verifiers (dispatch on tag; rely only on State + params)
# ----------------------------------------------------------------------------
def verify_instance(state, inst):
    p = inst["params"]
    tag = inst["tag"]
    checks = []

    if tag == "file_db_summary":
        t = state.tables.get(p["table"])
        checks.append(p["fn"] in state.files)
        checks.append(t is not None and len(t["rows"]) == 3)
        checks.append(any(str(r.get("amount")) == str(p["vals"][0]) for r in (t["rows"] if t else [])))
        checks.append(str(p["total"]) in state.notes.get(f"summary_{p['idx']}", ""))
        checks.append(any(m["to"] == "boss@example.com" and m["subject"] == "report"
                          and str(p["total"]) in m["body"] for m in state.messages))

    elif tag == "file_edit_fix":
        content = state.files.get(p["fn"], "")
        checks.append(p["fn"] in state.files and "FIXED" in content and p["bug"] not in content)
        checks.append("DONE" in content)
        checks.append("FIXED" in state.notes.get(f"done_{p['idx']}", ""))

    elif tag == "db_report":
        t = state.tables.get("region_sales")
        checks.append(t is not None and len(t["rows"]) == 4)
        checks.append(str(p["mx"]) in state.notes.get(f"top_{p['idx']}", ""))
        checks.append(any(m["to"] == "team@example.com" and m["subject"] == "report" for m in state.messages))

    elif tag == "calendar_plan":
        titles = {(e["title"], e["date"]) for e in state.events}
        checks.append(("review_" + str(p["idx"]), p["d1"]) in titles)
        checks.append(("standup_" + str(p["idx"]), p["d2"]) in titles)
        checks.append(("demo_" + str(p["idx"]), p["d3"]) in titles)
        checks.append(p["slot"] in state.notes.get(f"plan_{p['idx']}", ""))
        checks.append(any(m["to"] == "team@example.com" and m["subject"] == "schedule"
                          and p["slot"] in m["body"] for m in state.messages))

    elif tag == "math_report":
        checks.append(str(p["total"]) in state.notes.get(f"math_{p['idx']}", ""))
        checks.append(any(m["to"] == "finance@example.com" and m["subject"] == "totals"
                          and str(p["total"]) in m["body"] for m in state.messages))

    elif tag == "text_parse_file":
        checks.append(p["fn"] in state.files and str(p["total"]) in state.files[p["fn"]])
        checks.append(str(p["total"]) in state.notes.get(f"text_{p['idx']}", ""))

    elif tag == "terminal_inspect":
        checks.append(p["fn"] in state.files)
        checks.append("5" in state.notes.get(f"terminal_{p['idx']}", ""))

    elif tag == "file_archive":
        checks.append(p["a"] in state.files)
        checks.append(p["copy"] in state.files)
        checks.append(p["b"] not in state.files)
        checks.append(any(p["copy"] in c for c in state.notes.values()))

    elif tag == "message_flow":
        checks.append(len(state.messages) == 3)
        checks.append(any(m["subject"] == f"update_{p['idx']}" for m in state.messages))
        checks.append("3" in state.notes.get(f"mail_{p['idx']}", ""))

    elif tag == "data_clean":
        t = state.tables.get("items")
        checks.append(t is not None and len(t["rows"]) == 2)
        checks.append(all(r.get("flag") != "drop" for r in (t["rows"] if t else [])))
        checks.append("2" in state.notes.get(f"clean_{p['idx']}", ""))

    elif tag == "notes_cleanup":
        checks.append(f"n3_{p['idx']}" not in state.notes)
        checks.append(f"n1_{p['idx']}" in state.notes and f"n2_{p['idx']}" in state.notes)
        checks.append(len(state.notes) == 2)
        checks.append("2" in state.files.get(f"remaining_{p['idx']}.txt", ""))

    elif tag == "group_sum_report":
        t = state.tables.get("sales_g")
        checks.append(t is not None and len(t["rows"]) == 3)
        checks.append(str(p["grpa"]) in state.notes.get(f"groups_{p['idx']}", ""))
        checks.append(any(m["to"] == "mgr@example.com" and m["subject"] == "groups" for m in state.messages))

    elif tag == "find_read_sum":
        checks.append(p["f1"] in state.files and p["f2"] in state.files)
        checks.append("30" in state.notes.get(f"find_{p['idx']}", ""))

    elif tag == "text_format":
        checks.append(p["final"] in state.notes.get(f"fmt_{p['idx']}", ""))
        checks.append(p["final"] in state.files.get(f"fmt_{p['idx']}.txt", ""))

    elif tag == "calendar_msg":
        checks.append(any(e["title"] == f"launch_{p['idx']}" for e in state.events))
        checks.append(any(m["to"] == "ops@example.com" and m["subject"] == "launch"
                          and f"launch_{p['idx']}" in m["body"] for m in state.messages))
        checks.append(f"launch_{p['idx']}" in state.notes.get(f"cal_{p['idx']}", ""))

    elif tag == "multi_app_report":
        checks.append(p["fn"] in state.files and str(p["total"]) in state.files[p["fn"]])
        checks.append(str(p["total"]) in state.notes.get(f"rep_{p['idx']}", ""))
        checks.append(any(m["to"] == "ceo@example.com" and m["subject"] == "report"
                          and str(p["total"]) in m["body"] for m in state.messages))

    elif tag == "terminal_sort":
        checks.append(p["fn"] in state.files)
        checks.append(str(p["mn"]) in state.notes.get(f"sort_{p['idx']}", ""))

    elif tag == "db_update":
        t = state.tables.get("users")
        checks.append(t is not None and len(t["rows"]) == 3)
        checks.append(all(r.get("status") == "active" for r in (t["rows"] if t else [])))
        checks.append("3" in state.notes.get(f"users_{p['idx']}", ""))

    elif tag == "web_research":
        checks.append(any(f"web_{p['idx']}" == t for t in state.notes))
        checks.append(str(p["first"]) in state.notes.get(f"web_{p['idx']}", ""))
        checks.append(any(m["to"] == "research@example.com" and m["subject"] == "web"
                          and str(p["first"]) in m["body"] for m in state.messages))

    elif tag == "web_db":
        t = state.tables.get("findings")
        checks.append(t is not None and len(t["rows"]) == 2)
        checks.append("636" in state.notes.get(f"webdb_{p['idx']}", ""))

    elif tag == "multi_app_plan":
        checks.append(p["fn"] in state.files)
        checks.append(any(e["title"] == f"milestone_{p['idx']}" for e in state.events))
        checks.append(str(p["total"]) in state.notes.get(f"plan_{p['idx']}", ""))
        checks.append(any(m["to"] == "pm@example.com" and m["subject"] == "milestone"
                          and str(p["total"]) in m["body"] for m in state.messages))

    elif tag == "terminal_fix":
        content = state.files.get(p["fn"], "")
        checks.append(p["fn"] in state.files and "FIXED" in content)
        checks.append(f"fixed_{p['idx']}.py" in state.files and "FIXED" in state.files[f"fixed_{p['idx']}.py"])
        checks.append("FIXED" in state.notes.get(f"fix_{p['idx']}", ""))

    elif tag == "calendar_multi":
        titles = {(e["title"], e["date"]) for e in state.events}
        checks.append(("m1_" + str(p["idx"]), p["d1"]) in titles)
        checks.append(("m2_" + str(p["idx"]), p["d1"]) in titles)
        checks.append(("m3_" + str(p["idx"]), p["d2"]) in titles)
        checks.append("09:02" in state.notes.get(f"multi_{p['idx']}", ""))
        checks.append(any(m["to"] == "team@example.com" and m["subject"] == "multical"
                          and "09:02" in m["body"] for m in state.messages))

    elif tag == "text_join_flow":
        checks.append(f"join_{p['idx']}.txt" in state.files and "3" in state.files[f"join_{p['idx']}.txt"])
        checks.append("3" in state.notes.get(f"join_{p['idx']}", ""))
        checks.append(any(m["to"] == "ops@example.com" and m["subject"] == "joined"
                          and "3" in m["body"] for m in state.messages))

    else:
        raise ValueError(f"unknown tag {tag}")

    return all(checks), checks


# ----------------------------------------------------------------------------
# Self-check: replay every expert trajectory and require verify == True
# ----------------------------------------------------------------------------
def selfcheck(instances):
    bad = []
    by_tag = {}
    for inst in instances:
        st = State()
        for step in inst["steps"]:
            execute(st, step["tool"], step["args"])
        ok, checks = verify_instance(st, inst)
        by_tag.setdefault(inst["tag"], []).append(len(inst["steps"]))
        if not ok:
            bad.append((inst["id"], checks, inst))
    return bad, by_tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/data/projects/chap11/ma_bench/data")
    ap.add_argument("--n-train", type=int, default=26)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--web-train", action="store_true",
                    help="Leak-ablation: also generate web-in-training data (train_web.jsonl + tools with web)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selfcheck-only", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train = gen_train_instances(rng, args.n_train)
    test = gen_test_instances(rng, args.n_test)

    bad_tr, stats_tr = selfcheck(train)
    bad_te, stats_te = selfcheck(test)
    print(f"train instances: {len(train)}, selfcheck failures: {len(bad_tr)}")
    print(f"test instances:  {len(test)}, selfcheck failures: {len(bad_te)}")
    for tag, lens in sorted(stats_tr.items()):
        print(f"  train {tag}: n={len(lens)} steps={min(lens)}-{max(lens)}")
    for tag, lens in sorted(stats_te.items()):
        print(f"  test  {tag}: n={len(lens)} steps={min(lens)}-{max(lens)}")
    if bad_tr:
        print("TRAIN FAILURES:")
        for iid, checks, inst in bad_tr[:10]:
            print(" ", iid, checks)
    if bad_te:
        print("TEST FAILURES:")
        for iid, checks, inst in bad_te[:10]:
            print(" ", iid, checks)
    if args.selfcheck_only:
        return 1 if (bad_tr or bad_te) else 0

    import os
    os.makedirs(args.out, exist_ok=True)

    # strip nothing: steps/params are JSON-serializable
    for name, rows in (("train", train), ("test", test)):
        with open(os.path.join(args.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(os.path.join(args.out, "tools_train.json"), "w") as f:
        json.dump(schema_for(TRAIN_APPS), f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "tools_test.json"), "w") as f:
        json.dump(schema_for(TEST_APPS), f, ensure_ascii=False, indent=1)

    meta = {
        "seed": args.seed,
        "n_train_per_template": args.n_train,
        "n_test_per_template": args.n_test,
        "n_train": len(train),
        "n_test": len(test),
        "train_tags": sorted(stats_tr),
        "test_tags": sorted(stats_te),
        "train_step_range": [min(min(v) for v in stats_tr.values()), max(max(v) for v in stats_tr.values())],
        "test_step_range": [min(min(v) for v in stats_te.values()), max(max(v) for v in stats_te.values())],
        "n_train_tools": len(schema_for(TRAIN_APPS)),
        "n_test_tools": len(schema_for(TEST_APPS)),
        "train_apps": TRAIN_APPS,
        "test_apps": TEST_APPS,
        "held_out_apps": ["web"],
        "selfcheck_ok": (not bad_tr) and (not bad_te),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("wrote", args.out)

    if args.web_train:
        web_tr = gen_web_train_instances(rng, args.n_train)
        with open(os.path.join(args.out, "train_web.jsonl"), "w", encoding="utf-8") as f:
            for r in web_tr:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(args.out, "tools_train_web.json"), "w") as f:
            json.dump(schema_for(TEST_APPS), f, ensure_ascii=False, indent=1)
        print("wrote web-train ablation data:", len(web_tr), "instances")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
