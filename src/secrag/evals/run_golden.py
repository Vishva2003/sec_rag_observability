"""Run the golden dataset through the agent as one LangFuse dataset run.
Judging is a separate step (judge.py) so judge calls never pollute latency or cost numbers.

    python -m secrag.evals.run_golden --golden evals/golden/golden_v3_reviewed.jsonl \
        --dataset sec-10k-golden-v3 --variant baseline-v3 --pass-n 1
Writes experiments/<variant>/golden_pass<N>.jsonl (answers, contexts, trace ids, gold source text).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import random
from collections import Counter
from langfuse import get_client, propagate_attributes
from langfuse.langchain import CallbackHandler

from secrag.agent.graph import GRAPH
from secrag.config import get_settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True, help="reviewed local .jsonl (holds the gold source text)")
    ap.add_argument("--dataset", required=True, help="LangFuse dataset name")
    ap.add_argument("--variant", required=True, help="e.g. baseline-v3, opt-small-router")
    ap.add_argument("--pass-n", type=int, default=1, help="repeat index; run each variant 3 times")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items (smoke test)")
    a = ap.parse_args()

    s = get_settings()
    lines = Path(a.golden).read_text(encoding="utf-8").splitlines()
    gold = {r["id"]: r for r in (json.loads(l) for l in lines if l.strip())}

    lf = get_client()
    
    items = sorted(lf.get_dataset(a.dataset).items, key=lambda i: i.id)
    random.Random(42).shuffle(items)          # fixed order: same sequence every pass and variant
    if a.limit:
        items = items[: a.limit]
    print("running", len(items), "items:", dict(Counter((i.metadata or {}).get("type") for i in items)))
    
    run_name = f"{a.variant}/pass{a.pass_n}"
    meta = {"variant": a.variant, "pass": str(a.pass_n), "synth_model": s.synth_model,
            "classify_model": s.classify_model, "num_ctx": str(s.num_ctx),
            "top_k_rerank": str(s.top_k_rerank),
            "use_extract": str(s.use_extract), "synth_prompt_label": s.synth_prompt_label}
    records: dict[str, dict] = {}

    def task(*, item, **kwargs):
        t0 = time.perf_counter()
        order = len(records)                      # order 0 includes model load: exclude from latency stats
        try:
            with propagate_attributes(session_id=f"golden-{run_name}", tags=[a.variant, "golden"],
                                        metadata=meta):
                st = GRAPH.invoke({"question": item.input["question"]},
                                    config={"callbacks": [CallbackHandler()]})
        except Exception as e:
            records[item.id] = {"error": repr(e)[:300], "order": order,
                                "wall_s": round(time.perf_counter() - t0, 3)}
            raise
        records[item.id] = {
            "order": order, "wall_s": round(time.perf_counter() - t0, 3), "answer": st["answer"],
            "route": st.get("route"), "extract_attempts": st.get("extract_attempts"),
            "extract_error": st.get("extract_error"),
            "context": [{"ticker": c["ticker"], "item": c["item"], "chunk_idx": c["chunk_idx"],
                        "rerank_score": round(c.get("rerank_score", 0.0), 4), "text": c["text"]}
                        for c in st.get("context", [])],
        }
        return st["answer"]                       # this becomes the trace output in LangFuse

    res = lf.run_experiment(name=f"{a.variant}-golden", run_name=run_name,
                            description="golden Q/A through the agent; scored separately by judge.py",
                            data=items, task=task, max_concurrency=1, metadata=meta)
    lf.flush()

    trace_of = {r.item.id: r.trace_id for r in res.item_results}
    out = Path(f"experiments/{a.variant}/golden_pass{a.pass_n}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for it in items:
            g = gold.get(it.id, {})
            fh.write(json.dumps({
                "item_id": it.id, "trace_id": trace_of.get(it.id), "type": (it.metadata or {}).get("type"),
                "question": it.input["question"], "reference_answer": (it.expected_output or {}).get("answer"),
                "gold_source_text": g.get("source_text", []), **records.get(it.id, {"error": "not run"}),
            }) + "\n")
    ok = sum("error" not in records.get(i.id, {"error": 1}) for i in items)
    print(f"{ok}/{len(items)} items ok -> {out}")
    if getattr(res, "experiment_url", None):
        print("LangFuse:", res.experiment_url)


if __name__ == "__main__":
    main()