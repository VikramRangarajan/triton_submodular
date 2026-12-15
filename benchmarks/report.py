"""Render the fullbench JSONL files as markdown speedup tables.

    python benchmarks/report.py benchmarks/results/full_vlm1152_v2.jsonl [...]
"""

import json
import sys
from collections import defaultdict


def load(paths):
    rows = []
    for p in paths:
        with open(p) as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def main():
    rows = load(sys.argv[1:])
    by = defaultdict(dict)
    meta = {}
    for r in rows:
        key = (r["dataset"], r["k"], r["function"], r["optimizer"])
        by[key][r["method"]] = r
        meta[key] = r
    order_func = []
    for r in rows:
        if r["function"] not in order_func:
            order_func.append(r["function"])
    order_opt = []
    for r in rows:
        if r["optimizer"] not in order_opt:
            order_opt.append(r["optimizer"])
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        for k in dict.fromkeys(r["k"] for r in rows if r["dataset"] == ds):
            print(f"\n### {ds}, k={k}\n")
            print(
                "| function | optimizer | CuteDSL ms | vs torch-opt | vs flash-greedy "
                "| vs triton | vs torch-naive | % of SOL |"
            )
            print("|---|---|---|---|---|---|---|---|")
            for fn in order_func:
                for op in order_opt:
                    d = by.get((ds, k, fn, op))
                    if not d or "cutedsl" not in d or d["cutedsl"]["ms"] != d["cutedsl"]["ms"]:
                        continue
                    c = d["cutedsl"]["ms"]
                    def sp(name):
                        v = d.get(name, {}).get("ms")
                        if v is None or v != v:
                            return "-"
                        return f"{v / c:.2f}x"
                    sol = d["cutedsl"].get("pct_peak")
                    sol_s = f"{sol:.0f}%" if sol else "-"
                    print(
                        f"| {fn} | {op} | {c:.3f} | {sp('torch_opt')} | {sp('flash_greedy')} "
                        f"| {sp('triton')} | {sp('torch_naive')} | {sol_s} |"
                    )


if __name__ == "__main__":
    main()
