"""Recompute verified/checks from stored executed traces against the current
(tightened) verifier without re-running the model.  Also refreshes summaries."""
import argparse
import json
import sys

sys.path.insert(0, "/mnt/data/scripts")
from step500_ma_bench import State, execute, verify_instance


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
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="all")
    args = ap.parse_args()

    d = json.load(open(args.inp))
    insts = d["instances"]
    changed = 0
    for r in insts:
        st = State()
        r.setdefault("params", {})
        for item in r["executed"]:
            if isinstance(item, dict):
                name, argv = item["name"], item["args"]
            else:
                name, argv = item, {}
            execute(st, name, argv)
        ok, checks = verify_instance(st, r)
        if bool(ok) != r["verified"]:
            changed += 1
        r["verified"] = bool(ok)
        r["checks"] = checks

    agg = summarize(insts, args.name)
    web = [r for r in insts if r["tag"] in ("web_research", "web_db")]
    novel = [r for r in insts if r["tag"] in ("multi_app_plan", "terminal_fix", "calendar_multi", "text_join_flow")]
    trained = [r for r in insts if r not in web and r not in novel]
    agg.update(summarize(web, "web_heldout"))
    agg.update(summarize(novel, "novel_combo"))
    agg.update(summarize(trained, "trained_apps"))
    grouped = {}
    for r in insts:
        grouped.setdefault(r["tag"], []).append(r)
    by_tag = {t: summarize(rows, t) for t, rows in grouped.items()}
    agg["by_tag"] = by_tag
    agg["n_total"] = len(insts)
    agg["reverified"] = True
    agg["changed"] = changed
    d["summary"] = agg
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    print(json.dumps(agg, ensure_ascii=False, indent=1))
    print("MA_REVERIFY_OK", args.out, "changed", changed)


if __name__ == "__main__":
    main()
