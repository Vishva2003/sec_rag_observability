from __future__ import annotations

import math
from functools import lru_cache

import torch
from langfuse import get_client, observe
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from secrag.config import get_settings

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache
def _embedder() -> SentenceTransformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(get_settings().embed_model, device=device)


@lru_cache
def _qdrant() -> QdrantClient:
    return QdrantClient(url=get_settings().qdrant_url)


def _preview(chunks: list[dict]) -> list[dict]:
    return [{"ticker": c["ticker"], "item": c["item"], "chunk_idx": c["chunk_idx"],
            "score": round(c.get("score", 0), 4), "text": c["text"][:150]} for c in chunks]


@observe(name="retrieve", capture_output=False)   # newer SDKs also accept as_type="retriever"
def retrieve(question: str, k: int | None = None, tickers: list[str] | None = None) -> list[dict]:
    s = get_settings()
    k = k or s.top_k_retrieve
    vec = _embedder().encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()
    # one query per ticker so comparison questions get coverage of every company
    scopes = tickers or [None]
    k_each = k if len(scopes) == 1 else max(8, math.ceil(k / len(scopes)))
    out: list[dict] = []
    for t in scopes:
        flt = None if t is None else models.Filter(must=[models.FieldCondition(
            key="ticker", match=models.MatchValue(value=t))])
        res = _qdrant().query_points(s.qdrant_collection, query=vec, limit=k_each,
                                    query_filter=flt, with_payload=True)
        out += [{**p.payload, "score": p.score} for p in res.points]
    bad = [c for c in out if "ticker" not in c]
    if bad:
        print("BAD CANDIDATE:", {k: str(v)[:60] for k, v in bad[0].items()}, "| bad:", len(bad), "of", len(out))
    get_client().update_current_span(
        output=_preview(out), metadata={"n_candidates": len(out), "tickers": tickers or []})
    return out