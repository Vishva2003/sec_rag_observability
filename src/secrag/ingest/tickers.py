"""The 50-company corpus: sector-diverse so cross-company questions and eval variety are possible."""

TICKERS_BY_SECTOR: dict[str, list[str]] = {
    "tech": ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "ORCL", "CRM", "ADBE",
            "INTC", "AMD", "CSCO"],
    "financials": ["JPM", "BAC", "GS", "V", "MA", "WFC", "MS", "AXP"],
    "healthcare": ["JNJ", "UNH", "PFE", "LLY", "MRK", "ABBV"],
    "energy": ["XOM", "CVX", "COP"],
    "consumer": ["WMT", "COST", "HD", "MCD", "NKE", "SBUX", "KO", "PEP", "PG"],
    "industrials": ["CAT", "BA", "GE", "HON", "UPS", "LMT"],
    "comms_media": ["T", "VZ", "DIS", "NFLX"],
    "utilities": ["NEE"],
}

TICKERS: list[str] = [t for group in TICKERS_BY_SECTOR.values() for t in group]
SECTOR_OF: dict[str, str] = {t: s for s, ts in TICKERS_BY_SECTOR.items() for t in ts}

assert len(TICKERS) == 50 and len(set(TICKERS)) == 50, "corpus must be 50 unique tickers"
