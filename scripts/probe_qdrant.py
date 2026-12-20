from qdrant_client import QdrantClient, models

empty = models.Filter(must=[models.IsEmptyCondition(is_empty=models.PayloadField(key="ticker"))])
for url in ("http://127.0.0.1:6333", "http://localhost:6333"):
    c = QdrantClient(url=url)
    print(url, "| collections:", [x.name for x in c.get_collections().collections],
            "| points:", c.count("sec_10k_chunks").count,
            "| missing ticker:", c.count("sec_10k_chunks", count_filter=empty).count)
    for x in c.scroll("sec_10k_chunks", scroll_filter=empty, limit=2, with_payload=True)[0]:
        print("   bad point:", x.id, sorted(x.payload.keys()), str(x.payload)[:150])
        