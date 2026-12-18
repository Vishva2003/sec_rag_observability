"""Download the latest 10-K primary document for each ticker from SEC EDGAR.

Endpoints used (all public, no API key):
  - https://www.sec.gov/files/company_tickers.json          ticker -> CIK
  - https://data.sec.gov/submissions/CIK##########.json     filing index per company
  - https://www.sec.gov/Archives/edgar/data/<cik>/<acc>/<primaryDocument>   the filing itself

SEC fair-access policy: descriptive User-Agent required, max 10 req/s. We stay ~4 req/s.
Idempotent: files already on disk are skipped; manifest.jsonl is rewritten from disk state.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx

from secrag.config import get_settings
from secrag.ingest.tickers import SECTOR_OF, TICKERS

RAW_DIR = Path("data/raw")
MIN_INTERVAL = 0.25  # seconds between requests
_last_request = 0.0


def _get(client: httpx.Client, url: str, retries: int = 4) -> httpx.Response:
    """Rate-limited GET with exponential backoff on 429/5xx/network errors."""
    global _last_request
    for attempt in range(retries):
        wait = MIN_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        try:
            r = client.get(url, timeout=60, follow_redirects=True)
        except httpx.TransportError:
            time.sleep(2**attempt)
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** (attempt + 1))
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"Failed after {retries} attempts: {url}")


def pick_10k(submissions: dict, report_year: int | None = None) -> dict | None:
    """Choose the most recent plain 10-K (not 10-K/A, not 10-KT) from a submissions JSON.

    `filings.recent` is column-oriented: parallel lists keyed by field name.
    If report_year is given, pick the 10-K whose period of report falls in that year.
    """
    recent = submissions["filings"]["recent"]
    rows = [
        {k: recent[k][i] for k in ("form", "accessionNumber", "primaryDocument",
                                "filingDate", "reportDate")}
        for i in range(len(recent["form"]))
    ]
    rows = [r for r in rows if r["form"] == "10-K" and r["primaryDocument"]]
    if report_year is not None:
        rows = [r for r in rows if r["reportDate"].startswith(str(report_year))]
    return max(rows, key=lambda r: r["filingDate"], default=None)


def download_all(tickers: list[str], report_year: int | None, out_dir: Path = RAW_DIR) -> list[dict]:
    s = get_settings()
    if "example.com" in s.sec_user_agent:
        raise SystemExit("Set SEC_USER_AGENT in .env to 'Your Name your@email' (SEC requires it).")

    manifest: list[dict] = []
    failures: list[tuple[str, str]] = []
    with httpx.Client(headers={"User-Agent": s.sec_user_agent, "Accept-Encoding": "gzip, deflate"}) as client:
        cik_map = {
            row["ticker"].upper(): int(row["cik_str"])
            for row in _get(client, "https://www.sec.gov/files/company_tickers.json").json().values()
        }
        for t in tickers:
            try:
                cik = cik_map[t]
                subs = _get(client, f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
                f = pick_10k(subs, report_year)
                if f is None:
                    raise LookupError("no matching 10-K in filings.recent")
                acc_nodash = f["accessionNumber"].replace("-", "")
                url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{f['primaryDocument']}"
                ext = Path(f["primaryDocument"]).suffix or ".htm"
                dest = out_dir / t / f"{t}_10K_{f['reportDate']}{ext}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists() and dest.stat().st_size > 0:
                    status = "cached"
                else:
                    dest.write_bytes(_get(client, url).content)
                    status = "downloaded"
                manifest.append({
                    "ticker": t, "company": subs.get("name"), "sector": SECTOR_OF.get(t),
                    "cik": cik, "accession": f["accessionNumber"], "filing_date": f["filingDate"],
                    "report_date": f["reportDate"], "fiscal_year_end": subs.get("fiscalYearEnd"),
                    "source_url": url, "path": str(dest), "bytes": dest.stat().st_size,
                })
                print(f"[{status:10}] {t:6} {f['reportDate']}  {dest.stat().st_size/1e6:5.1f} MB")
            except Exception as e:  # keep going; report at the end
                failures.append((t, repr(e)))
                print(f"[FAILED    ] {t:6} {e!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "manifest.jsonl"
    merged = {}
    if mpath.exists():
        for line in mpath.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                merged[row["ticker"]] = row
    merged.update({m["ticker"]: m for m in manifest})
    with mpath.open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in merged.values())
    print(f"\n{len(manifest)}/{len(tickers)} ok this run; manifest now holds {len(merged)} companies")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tickers", nargs="*", default=TICKERS, help="default: the 50-company corpus")
    ap.add_argument("--report-year", type=int, default=None,
                    help="pin the period-of-report year (e.g. 2025) for a consistent corpus; "
                        "default: latest 10-K per company")
    args = ap.parse_args()
    download_all([t.upper() for t in args.tickers], args.report_year)


if __name__ == "__main__":
    main()
