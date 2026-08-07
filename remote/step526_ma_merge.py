"""Merge the two eval shard JSONs into one results file."""
import argparse
import json


def summarize(rows, name):
    if not rows:
        return {f"{name}_n": 0}
    return {
        f"{name}_n": len(rows),
        f"{name}_pass": round(sum(r["verified"] for r in rows) / len(rows), 4),
        f"{name}_step_acc": round(sum(r["step_acc"] for r in rows) / len(rows), 4),
        f"{name}_args_acc": round(sum(r["args_acc"] for r in rows) / len(rows), 4),
        f"{name}_exact_plan": round(sum(r["exact_plan"] for r in rows) / len(rows), 4),
        f"{name}_exec_errors": int(sum(r["exec_errors"] for r in rows)),
        f"{name}_avg_calls": round(sum(r["calls"] for r in rows) / len(rows), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="all")
    args = ap.parse_args()

    instances = []
    adapter = ""
    for p in args.shards:
        d = json.load(open(p))
        instances.extend(d["instances"])
        adapter = d["summary"].get("adapter", "")
    instances.sort(key=lambda r: r["id"])

    agg = summarize(instances, args.name)
    web = [r for r in instances if r["tag"] in ("web_research", "web_db")]
    novel = [r for r in instances if r["tag"] in ("multi_app_plan", "terminal_fix", "calendar_multi", "text_join_flow")]
    trained = [r for r in instances if r not in web and r not in novel]
    agg.update(summarize(web, "web_heldout"))
    agg.update(summarize(novel, "novel_combo"))
    agg.update(summarize(trained, "trained_apps"))
    by_tag = {}
    grouped = {}
    for r in instances:
        grouped.setdefault(r["tag"], []).append(r)
    for tag, rows in grouped.items():
        by_tag[tag] = summarize(rows, tag)
    agg["by_tag"] = by_tag
    agg["n_total"] = len(instances)
    agg["adapter"] = adapter
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": agg, "instances": instances}, f, ensure_ascii=False, indent=1)
    print(json.dumps(agg, ensure_ascii=False, indent=1))
    print("MA_MERGE_OK", args.out)


if __name__ == "__main__":
    main()
