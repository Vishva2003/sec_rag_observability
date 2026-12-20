from qdrant_client import QdrantClient

c = QdrantClient("http://127.0.0.1:6333")
missing, shapes, off, n = 0, {}, None, 0
while True:
    pts, off = c.scroll("sec_10k_chunks", limit=1000, offset=off, with_payload=True)
    for p in pts:
        n += 1
        keys = tuple(sorted((p.payload or {}).keys()))
        if "ticker" not in keys:
            missing += 1
            shapes.setdefault(keys, []).append(p.id)
    if off is None:
        break
print("scanned", n, "| payloads without ticker:", missing)
for k, ids in shapes.items():
    print("  keys", k, "| n", len(ids), "| e.g.", ids[:2])
    