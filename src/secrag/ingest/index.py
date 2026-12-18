"""Chunk parsed filings, embed with bge-small on GPU, upsert into Qdrant.

Idempotent: point ids are uuid5(ticker|item|chunk_idx), so re-running overwrites, not duplicates.
Payload carries ticker/sector/fiscal_year/item so retrieval can filter and LangFuse spans can
log which section answered a question.
"""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from tqdm import tqdm

import re
from secrag.ingest.tables import compact_tables
from secrag.config import get_settings
from secrag.ingest.chunk import chunk_text
from secrag.ingest.sections import split_items

PROC = Path("data/processed")
RAW = Path("data/raw")
NS = uuid.UUID("6f1c2b9e-0000-4000-8000-5ec7a9000000")


def build_points(meta: dict, md: str) -> tuple[list[str], list[dict], list[str]]:
    """Return (texts_to_embed, payloads, ids) for one filing."""
    md = compact_tables(md)                         # <- new
    fy = meta["report_date"][:4]
    texts, payloads, ids = [], [], []
    for sec in split_items(md):
        for i, ch in enumerate(chunk_text(sec.text)):
            if len(re.sub(r"[\W_]+", "", ch)) < 120:  # <- new: skip header-only/empty chunks
                continue
            header = f"{meta['company']} ({meta['ticker']}) FY{fy} 10-K | Item {sec.item}: {sec.title}"
            texts.append(f"{header}\n\n{ch}")           # embedded text carries context
            payloads.append({
                "text": ch, "ticker": meta["ticker"], "company": meta["company"],
                "sector": meta["sector"], "fiscal_year": int(fy), "item": sec.item,
                "item_title": sec.title, "chunk_idx": i, "filing_date": meta["filing_date"],
                "source_url": meta["source_url"],
            })
            ids.append(str(uuid.uuid5(NS, f"{meta['ticker']}|{fy}|{sec.item}|{i}")))
    return texts, payloads, ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    manifest = [json.loads(l) for l in (RAW / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.tickers:
        manifest = [m for m in manifest if m["ticker"] in {t.upper() for t in args.tickers}]
    if not manifest:
        raise SystemExit("manifest.jsonl is empty: run secrag-download first (nothing was deleted).")

    import torch
    from qdrant_client import QdrantClient, models
    from sentence_transformers import SentenceTransformer

    s = get_settings()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(s.embed_model, device=device)
    dim = model.get_embedding_dimension()
    print(f"embedder={s.embed_model} dim={dim} device={device}")

    qc = QdrantClient(url=s.qdrant_url)
    col = s.qdrant_collection
    if args.recreate and qc.collection_exists(col):
        qc.delete_collection(col)
    if not qc.collection_exists(col):
        qc.create_collection(col, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
        for field in ("ticker", "sector", "item"):
            qc.create_payload_index(col, field, models.PayloadSchemaType.KEYWORD)
        qc.create_payload_index(col, "fiscal_year", models.PayloadSchemaType.INTEGER)

    total = 0
    for meta in tqdm(manifest, desc="index"):
        md_path = PROC / f"{meta['ticker']}.md"
        if not md_path.exists():
            tqdm.write(f"skip {meta['ticker']}: not parsed")
            continue
        texts, payloads, ids = build_points(meta, md_path.read_text(encoding="utf-8"))
        vecs = model.encode(texts, batch_size=args.batch, normalize_embeddings=True, show_progress_bar=False)
        for j in range(0, len(ids), 256):
            qc.upsert(col, points=[
                models.PointStruct(id=ids[k], vector=vecs[k].tolist(), payload=payloads[k])
                for k in range(j, min(j + 256, len(ids)))
            ])
        total += len(ids)
        tqdm.write(f"{meta['ticker']}: {len(ids)} chunks")
    print(f"done: {total} chunks -> {col} ({qc.count(col).count} points in collection)")


if __name__ == "__main__":
    main()
