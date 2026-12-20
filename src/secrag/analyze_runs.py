import json
import statistics as st
import sys
from collections import Counter

path = sys.argv[1] if len(sys.argv) > 1 else "experiments/baseline-v3/runs.jsonl"
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
errors = [r for r in rows if "error" in r]
rows = [r for r in rows if "error" not in r and "warmup" not in r["tags"]]
print(f"errors: {len(errors)}  extract timeouts: {sum(bool(r.get('extract_error')) for r in rows)}")
walls = sorted(r["wall_s"] for r in rows)
pct = lambda p: walls[min(len(walls) - 1, int(p * len(walls)))]
print(f"n={len(rows)}  wall p50={st.median(walls):.1f}s  p95={pct(.95):.1f}s  max={walls[-1]:.1f}s")

ok = sum(r["route"]["question_type"] == r["expected_type"] for r in rows)
print(f"classifier agreement with expected_type: {ok}/{len(rows)} ({ok/len(rows):.0%})")
print("confusions:", Counter((r["expected_type"], r["route"]["question_type"]) for r in rows
                            if r["route"]["question_type"] != r["expected_type"]).most_common(5))
print("extract retries:", sum((r.get("extract_attempts") or 1) > 1 for r in rows))
print("empty answers:", sum(not r["answer"].strip() for r in rows))

fd = [r for r in rows if r["route"]["question_type"] == "out_of_scope" and r["expected_type"] != "out_of_scope"]
print(f"FALSE DECLINES: {len(fd)}/{len(rows)}")
for r in fd[:8]:
    print("  -", r["question"])
co = [r for r in rows if r["session_id"].startswith("co-")]
hit = sum(r["session_id"][3:] in r["route"]["tickers"] for r in co)
print(f"ticker recall on single-company questions: {hit}/{len(co)}")