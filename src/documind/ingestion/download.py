"""Download the latest 10-K for each ticker from SEC EDGAR (reproducible, polite to the API).

Usage: python -m documind.ingestion.download --tickers AAPL MSFT NVDA
SEC requires a descriptive User-Agent: set SEC_USER_AGENT in .env.
"""

from __future__ import annotations

import argparse
import json
import time

import httpx

from documind.config import get_settings

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
DOC_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"


def _get(client: httpx.Client, url: str) -> httpx.Response:
    time.sleep(0.15)  # stay well under SEC's 10 req/s limit
    r = client.get(url)
    r.raise_for_status()
    return r


def latest_10k(client: httpx.Client, cik: int) -> dict | None:
    recent = _get(client, SUBMISSIONS_URL.format(cik=cik)).json()["filings"]["recent"]
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            return {
                "accession": recent["accessionNumber"][i],
                "doc": recent["primaryDocument"][i],
                "filing_date": recent["filingDate"][i],
                "report_date": recent["reportDate"][i],
            }
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", required=True)
    args = ap.parse_args()

    s = get_settings()
    s.raw_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": s.sec_user_agent}
    with httpx.Client(headers=headers, timeout=60, follow_redirects=True) as client:
        tickers = {v["ticker"]: v for v in _get(client, TICKER_MAP_URL).json().values()}
        for t in args.tickers:
            info = tickers.get(t.upper())
            if not info:
                print(f"[skip] unknown ticker {t}")
                continue
            cik = int(info["cik_str"])
            meta = latest_10k(client, cik)
            if not meta:
                print(f"[skip] no 10-K found for {t}")
                continue
            url = DOC_URL.format(cik=cik, acc=meta["accession"].replace("-", ""), doc=meta["doc"])
            html = _get(client, url).text
            (s.raw_dir / f"{t.upper()}.html").write_text(html, encoding="utf-8")
            meta |= {"ticker": t.upper(), "company": info["title"], "url": url}
            (s.raw_dir / f"{t.upper()}.json").write_text(json.dumps(meta, indent=2))
            print(f"[ok] {t.upper()} {meta['report_date']} ({len(html) // 1024} KB)")


if __name__ == "__main__":
    main()
