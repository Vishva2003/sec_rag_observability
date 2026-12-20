import json
import statistics as st
import sys
from collections import defaultdict


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


variant = sys.argv[1]
pooled = defaultdict(list)
for n in (1, 2, 3):
    rows = [json.loads(l) for l in open(f"experiments/{variant}/golden_pass{n}.jsonl", encoding="utf-8") if l.strip()]
    ok = [r for r in rows if "error" not in r and r.get("order", 0) > 0]      # order 0 includes model load
    w = [r["wall_s"] for r in ok]
    print(f"pass{n}: n={len(w)}  p50={st.median(w):.2f}s  p95={pct(w, .95):.2f}s  mean={st.mean(w):.2f}s")
    for r in ok:
        pooled[r["type"]].append(r["wall_s"])
        pooled["ALL"].append(r["wall_s"])
print()
for t in ("ALL", "narrative", "numeric", "comparison", "unanswerable"):
    w = pooled[t]
    if w:
        print(f"{t:13} n={len(w):3}  p50={st.median(w):.2f}s  p95={pct(w, .95):.2f}s")