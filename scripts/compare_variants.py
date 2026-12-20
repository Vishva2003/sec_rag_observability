"""Paired comparison of two judged golden runs.   python scripts/compare_variants.py <baseline_scored.jsonl> <variant_scored.jsonl>

Per metric: mean of (variant - baseline) over the items both runs scored, with a 95% paired-bootstrap interval.
Gated metrics (faithfulness, correctness) pass if the interval's lower bound is above -0.03 (non-inferiority).
"""
import json
import random
import statistics as st
import sys
from collections import defaultdict

METRICS = ["faithfulness", "correctness", "relevance", "numeric_match", "numbers_grounded", "retrieval_recall", "false_decline"]
GATED = {"faithfulness", "correctness"}
MARGIN = -0.03


def load(path):
    return {r["item_id"]: r for r in map(json.loads, open(path, encoding="utf-8")) if r.get("scores")}


def boot_ci(diffs, n=10000, seed=0):
    rng, k = random.Random(seed), len(diffs)
    means = sorted(st.mean(rng.choices(diffs, k=k)) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


base, var = load(sys.argv[1]), load(sys.argv[2])
ids = sorted(set(base) & set(var))
same = sum(base[i]["answer"] == var[i]["answer"] for i in ids)
print(f"items scored in both runs: {len(ids)} | identical answers: {same}/{len(ids)}\n")
print(f"{'metric':18}{'n':>4}{'baseline':>10}{'variant':>9}{'diff':>8}   95% CI            verdict")
for m in METRICS:
    pairs = [(base[i]["scores"][m], var[i]["scores"][m]) for i in ids if m in base[i]["scores"] and m in var[i]["scores"]]
    if not pairs:
        continue
    d = [v - b for b, v in pairs]
    lo, hi = boot_ci(d)
    verdict = ("PASS (non-inferior)" if lo > MARGIN else "FAIL") if m in GATED else ""
    print(f"{m:18}{len(d):4}{st.mean(b for b, _ in pairs):10.3f}{st.mean(v for _, v in pairs):9.3f}{st.mean(d):+8.3f}   [{lo:+.3f}, {hi:+.3f}]  {verdict}")

print("\nmean difference by type (variant - baseline):")
by = defaultdict(lambda: defaultdict(list))
for i in ids:
    for m in ("faithfulness", "correctness", "retrieval_recall"):
        if m in base[i]["scores"] and m in var[i]["scores"]:
            by[base[i]["type"]][m].append(var[i]["scores"][m] - base[i]["scores"][m])
for t in ("narrative", "numeric", "comparison", "unanswerable"):
    if t in by:
        print(f"  {t:13}" + "".join(f"  {m} {st.mean(v):+.3f} (n={len(v)})" for m, v in by[t].items()))