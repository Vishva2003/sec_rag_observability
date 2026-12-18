from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from langfuse import get_client, observe, propagate_attributes
from langfuse.langchain import CallbackHandler
from tqdm import tqdm

from secrag.agent.graph import GRAPH
from secrag.config import get_settings
from secrag.questions import build_questions


@observe(name="agent_run", capture_input=False, capture_output=False)
def run_question(question: str, session_id: str, tags: list[str], metadata: dict) -> dict:
    lf = get_client()
    # propagated metadata values should be short strings, so stringify defensively
    str_meta = {k: str(v)[:200] for k, v in metadata.items()}
    with propagate_attributes(session_id=session_id, user_id="harness", tags=tags,
                            metadata=str_meta, trace_name="agent_run"):
        lf.update_current_span(input=question)
        state = GRAPH.invoke({"question": question}, config={"callbacks": [CallbackHandler()]})
        lf.update_current_span(output=state["answer"])
    return {"trace_id": lf.get_current_trace_id(), "state": state}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--variant", default="baseline", help="tag for before/after filtering in LangFuse")
    ap.add_argument("--warmup", type=int, default=2, help="first N runs tagged 'warmup' (cold models)")
    ap.add_argument("--resume", action="store_true",
                        help="append to an existing runs.jsonl and continue where it stopped")
    args = ap.parse_args()

    s = get_settings()
    meta = {"variant": args.variant, "synth_model": s.synth_model, "classify_model": s.classify_model,
            "num_ctx": s.num_ctx, "top_k_retrieve": s.top_k_retrieve, "top_k_rerank": s.top_k_rerank,
            "extract_max_tokens": s.extract_max_tokens, "llm_timeout_s": s.llm_timeout_s}
    out_path = Path(f"experiments/{args.variant}/runs.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    qs = build_questions()[: args.n]
    start = 0
    if args.resume and out_path.exists():
        start = sum(1 for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip())

    with out_path.open("a" if start else "w", encoding="utf-8") as fh:
        for i in tqdm(range(start, len(qs)), initial=start, total=len(qs), desc=args.variant):
            q = qs[i]
            tags = [args.variant] + (["warmup"] if i < args.warmup else [])
            t0 = time.perf_counter()
            try:
                r = run_question(q["question"], q["session_id"], tags, meta)
            except Exception as e:                      # backstop: record and move on
                fh.write(json.dumps({**q, "error": repr(e)[:300], "tags": tags,
                                        "wall_s": round(time.perf_counter() - t0, 3)}) + "\n")
                fh.flush()
                continue
            st = r["state"]
            fh.write(json.dumps({
                **q, "trace_id": r["trace_id"], "wall_s": round(time.perf_counter() - t0, 3),
                "route": st["route"], "answer": st["answer"],
                "sources": [(c["ticker"], c["item"], c["chunk_idx"]) for c in st.get("context", [])],
                "extract_attempts": st.get("extract_attempts"),
                "extract_error": st.get("extract_error"), "tags": tags,
            }) + "\n")
            fh.flush()
    get_client().flush()


if __name__ == "__main__":
    main()