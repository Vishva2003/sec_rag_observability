"""Follow-up checks on the extract ablation.
    python scripts/variant_checks.py <baseline_scored.jsonl> <variant_scored.jsonl>

1. answer length by type (items answered in both runs)
2. per-type paired bootstrap 95% CI for faithfulness and correctness
3. the items whose correctness fell most / rose most
4. correlation between the change in answer length and the change in correctness
"""
import json
import random
import statistics as st
import sys
from collections import defaultdict

DECLINE = "That question is outside what I can answer"


def load(p):
    return {r["item_id"]: r for r in map(json.loads, open(p, encoding="utf-8")) if r.get("scores")}


def ci(d, n=10000, seed=0):
    rng, k = random.Random(seed), len(d)
    m = sorted(st.mean(rng.choices(d, k=k)) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n)]


base, var = load(sys.argv[1]), load(sys.argv[2])
ids = sorted(set(base) & set(var))
words = lambda r: len(r["answer"].split())
answered = [i for i in ids if not base[i]["answer"].startswith(DECLINE) and not var[i]["answer"].startswith(DECLINE)]
TYPES = ("narrative", "numeric", "comparison", "unanswerable")

print(f"1. ANSWER LENGTH, words per answer (items answered in both runs: {len(answered)})")
for t in TYPES:
    s = [i for i in answered if base[i]["type"] == t]
    if s:
        b, v = st.mean(words(base[i]) for i in s), st.mean(words(var[i]) for i in s)
        print(f"   {t:13} n={len(s):3}  baseline {b:6.1f}  variant {v:6.1f}  ({(v / b - 1) * 100:+.0f}%)")
b, v = st.mean(words(base[i]) for i in answered), st.mean(words(var[i]) for i in answered)
print(f"   {'ALL':13} n={len(answered):3}  baseline {b:6.1f}  variant {v:6.1f}  ({(v / b - 1) * 100:+.0f}%)")

print("\n2. PER-TYPE PAIRED DIFFERENCE (variant - baseline), 95% bootstrap CI. Reported, not gated.")
for t in TYPES:
    for m in ("correctness", "faithfulness"):
        d = [var[i]["scores"][m] - base[i]["scores"][m] for i in ids
            if base[i]["type"] == t and m in base[i]["scores"] and m in var[i]["scores"]]
        if len(d) >= 3:
            lo, hi = ci(d)
            print(f"   {t:13} {m:13} n={len(d):3}  {st.mean(d):+.3f}  [{lo:+.3f}, {hi:+.3f}]")

diffs = sorted(((var[i]["scores"]["correctness"] - base[i]["scores"]["correctness"], i) for i in ids
                if "correctness" in base[i]["scores"] and "correctness" in var[i]["scores"]))
def show(title, rows):
    print(f"\n{title}")
    for d, i in rows:
        print(f"   {i} [{base[i]['type']}] {d:+.2f}  recall={base[i]['scores'].get('retrieval_recall', '-')}  "
                f"words {words(base[i])}->{words(var[i])}  {base[i].get('question', '')[:70]}")
show("3a. LARGEST CORRECTNESS DROPS", diffs[:10])
show("3b. LARGEST CORRECTNESS GAINS", diffs[::-1][:10])

pairs = [(words(var[i]) - words(base[i]), var[i]["scores"]["correctness"] - base[i]["scores"]["correctness"])
        for i in answered if "correctness" in base[i]["scores"] and "correctness" in var[i]["scores"]]
try:
    print(f"\n4. corr(change in words, change in correctness) = {st.correlation(*zip(*pairs)):+.2f}  (n={len(pairs)})"
            "  -> near 0 means the gain is not just longer answers")
except st.StatisticsError:
    print("\n4. correlation undefined (no variation)")