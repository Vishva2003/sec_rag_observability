"""Where do latency, tokens and cost concentrate?   python scripts/stage_breakdown.py experiments/baseline-v3/runs.jsonl

Reads every observation of each trace listed in a runs file (LangFuse observations API v2) and aggregates:
    A. per graph stage (classify / retrieve / rerank / extract / synthesise): latency and share of the trace
    B. per LLM call (llm.*): calls, tokens in/out, notional cost and share
    C. what the slowest 5% of traces spend their time on
Warm-up rows and rows without a trace id are skipped.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict

from langfuse import get_client
from tqdm import tqdm

STAGES = ["classify", "retrieve", "rerank", "extract", "synthesise", "decline"]
LLM_STAGE = {"llm.classify": "classify", "llm.extract": "extract", "llm.synthesise": "synthesise"}


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else 0.0


def fetch(lf, trace_id: str) -> list:
    out, cursor = [], None
    while True:
        r = lf.api.observations.get_many(trace_id=trace_id, fields="basic,usage", limit=200, cursor=cursor)
        out += r.data
        cursor = getattr(r.meta, "cursor", None)
        if not cursor:
            return out


def secs(o) -> float:
    return (o.end_time - o.start_time).total_seconds() if o.end_time else 0.0


def analyse_trace(obs: list) -> dict | None:
    if not obs:
        return None
    by_id = {o.id: o for o in obs}
    total = (max(o.end_time for o in obs if o.end_time) - min(o.start_time for o in obs)).total_seconds()
    stage_s: dict[str, float] = defaultdict(float)
    for o in obs:                                  # outermost observation carrying a stage name
        if o.name in STAGES and not (o.parent_observation_id in by_id and by_id[o.parent_observation_id].name == o.name):
            stage_s[o.name] += secs(o)
    llm: dict[str, dict] = defaultdict(lambda: {"calls": 0, "in": 0, "out": 0, "cost": 0.0, "s": 0.0})
    for o in obs:
        if o.name in LLM_STAGE:
            d, u = llm[o.name], (o.usage_details or {})
            d["calls"] += 1
            d["in"] += u.get("input", 0)
            d["out"] += u.get("output", 0)
            d["cost"] += o.total_cost or sum((o.cost_details or {}).values())
            d["s"] += secs(o)
    return {"total": total, "stage": dict(stage_s), "llm": dict(llm)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.runs, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("trace_id") and "warmup" not in r.get("tags", [])]
    lf = get_client()
    traces = [t for t in (analyse_trace(fetch(lf, r["trace_id"])) for r in tqdm(rows, desc="fetch")) if t]
    n = len(traces)
    mean_total = st.mean(t["total"] for t in traces)
    print(f"\n{n} traces | trace latency p50 {pct([t['total'] for t in traces], .5):.1f}s  "
            f"p95 {pct([t['total'] for t in traces], .95):.1f}s  mean {mean_total:.1f}s")

    print("\nA. STAGES (latency; a stage includes its LLM call)")
    print(f"{'stage':12}{'runs':>6}{'mean s':>9}{'p50':>8}{'p95':>8}{'share of mean trace':>22}")
    covered = 0.0
    for s in STAGES:
        xs = [t["stage"][s] for t in traces if s in t["stage"]]
        if xs:
            share = sum(xs) / n / mean_total
            covered += share
            print(f"{s:12}{len(xs):6}{st.mean(xs):9.2f}{pct(xs, .5):8.2f}{pct(xs, .95):8.2f}{share:21.0%}")
    print(f"{'(overhead)':12}{'':>6}{'':>9}{'':>8}{'':>8}{1 - covered:21.0%}")

    print("\nB. LLM CALLS (notional cost; tokens)")
    print(f"{'call':16}{'calls':>7}{'tok in':>10}{'tok out':>10}{'cost $':>12}{'cost share':>12}{'mean s':>9}")
    agg = defaultdict(lambda: {"calls": 0, "in": 0, "out": 0, "cost": 0.0, "s": 0.0})
    for t in traces:
        for k, d in t["llm"].items():
            for f in d:
                agg[k][f] += d[f]
    tot_cost = sum(d["cost"] for d in agg.values()) or 1.0
    for k, d in sorted(agg.items(), key=lambda kv: -kv[1]["cost"]):
        print(f"{k:16}{d['calls']:7}{d['in']:10}{d['out']:10}{d['cost']:12.6f}{d['cost'] / tot_cost:12.0%}{d['s'] / max(1, d['calls']):9.2f}")
    print(f"{'TOTAL':16}{'':>7}{sum(d['in'] for d in agg.values()):10}{sum(d['out'] for d in agg.values()):10}{tot_cost:12.6f}")
    print(f"mean cost per trace: ${tot_cost / n:.6f}")

    slow = sorted(traces, key=lambda t: t["total"])[-max(1, round(0.05 * n)):]       # top 5% by latency
    print(f"\nC. SLOWEST 5% ({len(slow)} traces, mean {st.mean(t['total'] for t in slow):.1f}s)")
    for s in STAGES:
        xs = [t["stage"].get(s, 0.0) for t in slow]
        if any(xs):
            print(f"  {s:12}{st.mean(xs):7.2f}s  {sum(xs) / sum(t['total'] for t in slow):5.0%} of their time")


if __name__ == "__main__":
    main()