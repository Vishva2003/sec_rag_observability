"""Week 1 baseline: retrieve -> rerank -> synthesise. No LangGraph, no LangFuse yet.
The per-stage timings printed here are what LangFuse spans will capture in Week 2.
"""
from __future__ import annotations

import argparse
import time

from secrag.agent.llm import chat
from secrag.config import get_settings
from secrag.retrieval.rerank import rerank
from secrag.retrieval.search import retrieve

SYSTEM = (
    "You answer questions about SEC 10-K filings using ONLY the numbered excerpts provided. "
    "Cite sources inline like [1] or [2][3]. If the excerpts do not contain the answer, say so "
    "plainly instead of guessing. Keep numbers exact."
)


def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] {c['company']} ({c['ticker']}) FY{c['fiscal_year']}, Item {c['item']} "
        f"{c['item_title']}\n{c['text']}"
        for i, c in enumerate(chunks, 1)
    )


def answer(question: str, ticker: str | None = None) -> dict:
    s = get_settings()
    t = {}

    t0 = time.perf_counter()
    cands = retrieve(question, ticker=ticker)
    t["retrieve"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    top = rerank(question, cands)
    t["rerank"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    out = chat(s.synth_model, [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Excerpts:\n\n{build_context(top)}\n\nQuestion: {question}"},
    ], think=s.synth_think)
    t["synthesise"] = time.perf_counter() - t0
    return {"answer": out["text"], "sources": top, "usage": out, "timings": t}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--ticker")
    ap.add_argument("--repeat", type=int, default=1,
                    help="run N times and show only the last (earlier runs warm the models)")
    args = ap.parse_args()
    for _ in range(args.repeat):
        r = answer(args.question, args.ticker)
    print("\n" + r["answer"] + "\n")
    for i, c in enumerate(r["sources"], 1):
        print(f"[{i}] {c['ticker']} FY{c['fiscal_year']} Item {c['item']} "
            f"(rerank {c['rerank_score']:.2f})")
    u = r["usage"]
    print(f"\ntokens: prompt={u['prompt_tokens']} completion={u['completion_tokens']}")
    print("timings: " + "  ".join(f"{k}={v:.2f}s" for k, v in r["timings"].items()))


if __name__ == "__main__":
    main()