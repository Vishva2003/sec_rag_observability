"""Post-reindex sanity check:  python scripts/check_index.py"""
import json
import re
import statistics as st
from collections import Counter

from qdrant_client import QdrantClient

from secrag.config import get_settings

s = get_settings()
qc = QdrantClient(url=s.qdrant_url)
pts, off = [], None
while True:
    res, off = qc.scroll(s.qdrant_collection, limit=1000, offset=off, with_payload=True, with_vectors=False)
    pts += [p.payload for p in res]
    if off is None:
        break

have = {p["ticker"] for p in pts}
manifest = {json.loads(l)["ticker"] for l in open("data/raw/manifest.jsonl", encoding="utf-8")}
from secrag.ingest.tickers import TICKERS
print(f"chunks: {len(pts)}   tickers indexed: {len(have)}")
print("not downloaded:", sorted(set(TICKERS) - manifest), "| in manifest but not indexed:", sorted(manifest - have))

per_t = Counter(p["ticker"] for p in pts)
print(f"chunks per ticker: min {min(per_t.values())} ({min(per_t, key=per_t.get)}), "
    f"median {int(st.median(per_t.values()))}, max {max(per_t.values())} ({max(per_t, key=per_t.get)})")
print("by item:", Counter(p["item"] for p in pts).most_common(14))
full = Counter(p["ticker"] for p in pts if p["item"] == "FULL")
print("FULL-fallback chunks:", sum(full.values()), dict(full) if full else "")

lens = [len(p["text"]) for p in pts]
print(f"chunk chars: p10 {sorted(lens)[len(lens)//10]}, median {int(st.median(lens))}, "
    f"tiny(<300): {sum(l < 300 for l in lens)}")

tables = [p for p in pts if p["text"].count("|") > 10]
pad = lambda t: sum(c in " |-\n" for c in t) / max(1, len(t))
print(f"table chunks: {len(tables)}  mean padding ratio: {st.mean(pad(p['text']) for p in tables):.0%}")
ex = next((p for p in tables if len(re.findall(r"\d", p["text"])) > 60), None)
if ex:
    print(f"\n--- sample table chunk: {ex['ticker']} Item {ex['item']} ---\n{ex['text'][:900]}")