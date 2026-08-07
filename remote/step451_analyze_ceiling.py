"""Aggregate ceiling-sweep eval results into accuracy-vs-length tables (JSON + text)."""
import glob
import json
import os

OUT = "/mnt/data/projects/chap11/results/agent_math"


def analyze(path, tag):
    d = json.load(open(path, encoding="utf-8"))
    per = d["per_sample"]
    rows = {}
    for p in per:
        key = (p.get("kind") or "chain", p.get("length") or p.get("n_steps"))
        rows.setdefault(key, []).append(p)
    print(f"\n=== {tag} ===")
    print(f"{'kind':<6}{'len':>4}{'n':>4}{'final':>8}{'step':>8}{'allsteps':>9}{'tool':>7}{'avg_rounds':>11}")
    table = []
    for key in sorted(rows, key=lambda k: (k[0], k[1])):
        ps = rows[key]
        n = len(ps)
        final = sum(p["final_ok"] for p in ps) / n
        step = sum((p.get("step_accuracy") or 0) for p in ps) / n
        allsteps = sum(p.get("all_steps_ok", False) for p in ps) / n
        tool = sum(p["tool_called"] for p in ps) / n
        rounds = sum(p.get("turns", p.get("n_steps", 0)) for p in ps) / n
        print(f"{key[0]:<6}{key[1]:>4}{n:>4}{final:>8.3f}{step:>8.3f}{allsteps:>9.3f}{tool:>7.3f}{rounds:>11.1f}")
        table.append({"kind": key[0], "length": key[1], "n": n, "final": final,
                      "step": step, "allsteps": allsteps, "tool": tool, "avg_rounds": rounds})
    return table


def main():
    result = {}
    for path in sorted(glob.glob(f"{OUT}/eval_ceil_*.json")):
        tag = os.path.basename(path).replace("eval_ceil_", "").replace(".json", "")
        result[tag] = analyze(path, tag)
    with open(f"{OUT}/ceiling_analysis.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("\nceiling_analysis.json written")


if __name__ == "__main__":
    main()
