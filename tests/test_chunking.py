from secrag.ingest.chunk import chunk_text
from secrag.ingest.sections import split_items
from secrag.ingest.index import build_points

BODY = "Risk sentence about supply chains. " * 40

MD = f"""# Apple Inc.

Table of Contents

Item 1. Business
Item 1A. Risk Factors
Item 7. Management's Discussion

## Item 1. Business

{BODY}

## Item 1A. Risk Factors

{BODY}

{BODY}

**Item 7. Management's Discussion and Analysis**

{BODY}

| Segment | 2025 | 2024 |
| --- | --- | --- |
| Americas | 100 | 90 |
| Europe | 50 | 45 |
"""

def test_sections_ignore_toc_and_keep_real_items():
    secs = {s.item: s for s in split_items(MD)}
    assert set(secs) == {"1", "1A", "7"}
    assert len(secs["1A"].text) > len(secs["1"].text)

def test_item_10_not_confused_with_item_1():
    md = "Item 10. Directors\n\n" + "x " * 400 + "\n\nItem 1. Business\n\n" + "y " * 400
    assert {s.item for s in split_items(md)} == {"10", "1"}

def test_no_items_falls_back_to_full():
    assert split_items("just some text")[0].item == "FULL"

def test_chunks_respect_max_and_table_header_repeats():
    tbl = "| A | B |\n| --- | --- |\n" + "\n".join(f"| r{i} | {i} |" for i in range(400))
    chunks = chunk_text(tbl, max_chars=500, overlap=0)
    assert len(chunks) > 1 and all(len(c) <= 520 for c in chunks)
    assert all(c.startswith("| A | B |") for c in chunks)

def test_build_points_payload_and_stable_ids():
    meta = {"ticker": "AAPL", "company": "Apple Inc.", "sector": "tech", "report_date": "2025-09-27",
            "filing_date": "2025-10-31", "source_url": "u"}
    t1, p1, i1 = build_points(meta, MD)
    _, _, i2 = build_points(meta, MD)
    assert i1 == i2 and len(set(i1)) == len(i1)
    assert p1[0]["fiscal_year"] == 2025 and "Item 1" in t1[0]

def test_running_page_headers_keep_every_page():
    page = lambda n, tag: f"PART II\nItem {n}\n\n" + "revenue grew " * 40 + tag + "\n\n"
    doc = "Item 7\nItem 8\n\n" + "".join(page("7", f"p{i}") for i in range(5)) + page("8", "q0")
    by = {s.item: s.text for s in split_items(doc)}
    assert "p0" in by["7"] and "p4" in by["7"] and "q0" in by["8"]
