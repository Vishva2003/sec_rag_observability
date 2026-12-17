from __future__ import annotations

from functools import lru_cache

import torch
from langfuse import get_client, observe
from sentence_transformers import CrossEncoder

from secrag.config import get_settings


@lru_cache
def _reranker() -> CrossEncoder:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return CrossEncoder(get_settings().rerank_model, device=device, max_length=512)


@observe(name="rerank", capture_input=False, capture_output=False)
def rerank(question: str, chunks: list[dict], top_k: int | None = None) -> list[dict]:
    if not chunks:
        return []
    scores = _reranker().predict([(question, c["text"]) for c in chunks])
    ranked = sorted(zip(chunks, scores), key=lambda x: -x[1])
    top = [{**c, "rerank_score": float(sc)} for c, sc in ranked[: top_k or get_settings().top_k_rerank]]
    get_client().update_current_span(
        input={"question": question, "n_candidates": len(chunks)},
        output=[{"ticker": c["ticker"], "item": c["item"], "chunk_idx": c["chunk_idx"],
                "rerank_score": round(c["rerank_score"], 3)} for c in top],
        metadata={"top_k": len(top), "score_min": round(top[-1]["rerank_score"], 3),
                "score_max": round(top[0]["rerank_score"], 3)},
    )
    return top