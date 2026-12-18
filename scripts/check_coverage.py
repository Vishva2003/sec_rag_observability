"""How much of each parsed filing survives sectioning?  python scripts/check_coverage.py"""
import json
from pathlib import Path

from secrag.ingest.sections import split_items
from secrag.ingest.tables import compact_tables

rows = []
for line in open("data/raw/manifest.jsonl", encoding="utf-8"):
    m = json.loads(line)
    p = Path("data/processed") / f"{m['ticker']}.md"
    if not p.exists():
        continue
    md = compact_tables(p.read_text(encoding="utf-8"))
    secs = split_items(md)
    kept = sum(len(s.text) for s in secs)
    rows.append((kept / max(1, len(md)), m["ticker"], Path(m["path"]).stat().st_size // 1024,
                 len(md) // 1000, kept // 1000, [s.item for s in secs]))
rows.sort()
print("ticker coverage  raw_html_KB  md_k_chars  kept_k_chars  items")
for cov, t, kb, mdk, kk, items in rows[:15]:
    print(f"{t:6} {cov:7.0%} {kb:11} {mdk:11} {kk:13}  {','.join(items)[:70]}")
print(f"\nmedian coverage: {sorted(r[0] for r in rows)[len(rows) // 2]:.0%}")