"""Parse raw 10-K HTML -> markdown in data/processed/<TICKER>.md (cached).

Default parser: Docling (local, no cost). Fallback: --parser bs4 (BeautifulSoup, faster, cruder).
Docling's HTML backend on 5-10 MB inline-XBRL filings can be slow; if so use bs4 for the full run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

RAW = Path("data/raw")
PROC = Path("data/processed")


def _docling_md(path: Path) -> str:
    from docling.document_converter import DocumentConverter  # lazy: heavy import
    return DocumentConverter().convert(str(path)).document.export_to_markdown()


def _bs4_md(path: Path) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for t in soup(["script", "style"]):
        t.decompose()
    for tbl in soup.find_all("table"):
        rows = []
        for tr in tbl.find_all("tr"):
            cells = [" ".join(td.get_text(" ", strip=True).split()) for td in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c]
            if cells:
                rows.append("| " + " | ".join(cells) + " |")
        if len(rows) >= 2:
            rows.insert(1, "| " + " | ".join("---" for _ in rows[0].split("|")[1:-1]) + " |")
        tbl.replace_with(soup.new_string("\n\n" + "\n".join(rows) + "\n\n"))
    lines = [" ".join(l.split()) for l in soup.get_text("\n").splitlines()]
    return "\n\n".join(l for l in lines if l)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser", choices=["docling", "bs4"], default="docling")
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    PROC.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(l) for l in (RAW / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.tickers:
        manifest = [m for m in manifest if m["ticker"] in {t.upper() for t in args.tickers}]
    fn = _docling_md if args.parser == "docling" else _bs4_md
    for m in tqdm(manifest, desc=f"parse[{args.parser}]"):
        out = PROC / f"{m['ticker']}.md"
        if out.exists() and not args.force:
            continue
        try:
            out.write_text(fn(Path(m["path"])), encoding="utf-8")
        except Exception as e:
            tqdm.write(f"FAILED {m['ticker']}: {e!r}")


if __name__ == "__main__":
    main()
