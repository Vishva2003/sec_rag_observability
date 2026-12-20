"""Where do the gold chunks sit in the final context?   python scripts/gold_rank.py experiments/golden-baseline/golden_pass1.jsonl

For items that have gold source chunks, finds the rank (1 = best after rerank) of every gold chunk in the context the
LLM saw, and reports how many items would still contain ALL their gold chunks if the context were cut to the top k.
"""
import json
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
worst: dict[str, list] = defaultdict(list)       # type -> per item: rank of the lowest-ranked gold chunk, or None
for r in rows:
    gold = [g[:200] for g in r.get("gold_source_text", []) if g.strip()]
    if not gold or "context" not in r:
        continue
    texts = [c["text"][:200] for c in r["context"]]
    found = [texts.index(g) + 1 for g in gold if g in texts]
    worst[r["type"]].append(max(found) if len(found) == len(gold) else None)
    worst["ALL"].append(worst[r["type"]][-1])

ks = (1, 2, 3, 4, 5, 8)
print(f"{'type':13}{'items':>6}{'miss':>6}" + "".join(f"{'<=' + str(k):>7}" for k in ks) + "   (share of items with ALL gold chunks in the top k)")
for t in ("ALL", "narrative", "numeric", "comparison"):
    xs = worst.get(t)
    if xs:
        miss = sum(x is None for x in xs)
        print(f"{t:13}{len(xs):6}{miss:6}" + "".join(f"{sum(x is not None and x <= k for x in xs) / len(xs):7.0%}" for k in ks))