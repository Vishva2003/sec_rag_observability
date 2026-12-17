from secrag.ingest.edgar import pick_10k
from secrag.ingest.tickers import TICKERS

SUBS = {"filings": {"recent": {
    "form":            ["8-K", "10-K", "10-K/A", "10-K", "10-Q"],
    "accessionNumber": ["a1", "a2", "a3", "a4", "a5"],
    "primaryDocument": ["x.htm", "k25.htm", "ka.htm", "k24.htm", "q.htm"],
    "filingDate":      ["2026-01-05", "2025-11-01", "2025-12-01", "2024-11-01", "2026-02-01"],
    "reportDate":      ["", "2025-09-27", "2025-09-27", "2024-09-28", "2025-12-27"],
}}}

def test_latest_plain_10k():
    assert pick_10k(SUBS)["accessionNumber"] == "a2"   # skips 10-K/A and newer 10-Q

def test_report_year_pin():
    assert pick_10k(SUBS, 2024)["accessionNumber"] == "a4"
    assert pick_10k(SUBS, 2019) is None

def test_corpus_size():
    assert len(TICKERS) == 50
