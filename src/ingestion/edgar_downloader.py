"""
SEC EDGAR downloader.

Two data channels:
  1. XBRL company facts  →  data/xbrl/<ticker>.json
     Structured, machine-readable financials – used for all numeric metrics.
  2. HTML filing text    →  data/filings/<ticker>_<type>_<period>.html
     Full-text filings – used to build the RAG corpus.

Rate-limits: SEC asks for ≤10 req/s; we sleep 0.15 s between calls.
"""

import json
import time
import logging
from pathlib import Path
from typing import Optional

import requests

from src.config import COMPANIES, FILING_TYPES, FILING_YEARS, XBRL_DIR, FILING_DIR, SEC_HEADERS

log = logging.getLogger(__name__)
SLEEP = 0.15   # seconds between SEC requests


# ── Helpers ────────────────────────────────────────────────────────────────

def _get(url: str, **kw) -> requests.Response:
    time.sleep(SLEEP)
    r = requests.get(url, headers=SEC_HEADERS, timeout=30, **kw)
    r.raise_for_status()
    return r


def _cik_padded(cik: str) -> str:
    return cik.lstrip("0").zfill(10)


# ── XBRL company facts ─────────────────────────────────────────────────────

def download_xbrl_facts(ticker: str) -> dict:
    """
    Download all XBRL-tagged facts for *ticker* from the SEC company facts API.
    Saves to data/xbrl/<ticker>.json and returns the parsed dict.
    """
    cik = _cik_padded(COMPANIES[ticker]["cik"])
    out_path = XBRL_DIR / f"{ticker}.json"

    if out_path.exists():
        log.info(f"[XBRL] {ticker}: cache hit → {out_path}")
        return json.loads(out_path.read_text())

    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    log.info(f"[XBRL] {ticker}: downloading {url}")
    data = _get(url).json()
    out_path.write_text(json.dumps(data))
    log.info(f"[XBRL] {ticker}: saved {out_path}")
    return data


# ── Filing index & HTML download ───────────────────────────────────────────

def _get_filings_index(ticker: str) -> list[dict]:
    """
    Return a list of filing dicts from the SEC submissions API for *ticker*.
    Each dict has: accessionNumber, form, filingDate, primaryDocument.
    """
    cik = _cik_padded(COMPANIES[ticker]["cik"])
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    data = _get(url).json()

    filings = []
    recent = data.get("filings", {}).get("recent", {})
    if not recent:
        return filings

    keys = ["accessionNumber", "form", "filingDate", "primaryDocument"]
    rows = zip(*(recent.get(k, []) for k in keys))
    for accn, form, date, doc in rows:
        if form in FILING_TYPES:
            year = int(date[:4])
            if year in range(min(FILING_YEARS) - 1, max(FILING_YEARS) + 2):
                filings.append({
                    "accessionNumber": accn,
                    "form": form,
                    "filingDate": date,
                    "primaryDocument": doc,
                })

    # Also fetch older filings if available
    for page_key in data.get("filings", {}).get("files", []):
        fname = page_key.get("name", "")
        if not fname:
            continue
        extra_url = f"https://data.sec.gov/submissions/{fname}"
        try:
            extra = _get(extra_url).json()
            er = extra.get("recent", extra)
            e_keys = ["accessionNumber", "form", "filingDate", "primaryDocument"]
            for accn, form, date, doc in zip(*(er.get(k, []) for k in e_keys)):
                if form in FILING_TYPES:
                    year = int(date[:4])
                    if year in range(min(FILING_YEARS) - 1, max(FILING_YEARS) + 2):
                        filings.append({
                            "accessionNumber": accn,
                            "form": form,
                            "filingDate": date,
                            "primaryDocument": doc,
                        })
        except Exception as e:
            log.warning(f"[EDGAR] extra page {fname}: {e}")

    return filings


def _build_filing_url(cik_raw: str, accession: str, doc: str) -> str:
    cik = _cik_padded(cik_raw)
    accn_clean = accession.replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accn_clean}/{doc}"


def download_filings_html(ticker: str, max_per_type: int = 5) -> list[dict]:
    """
    Download HTML text for up to *max_per_type* filings per form type (10-K / 10-Q).
    Returns list of metadata dicts for downloaded filings.
    """
    cik_raw = COMPANIES[ticker]["cik"]
    all_filings = _get_filings_index(ticker)

    # Sort by date descending, cap per form type
    all_filings.sort(key=lambda x: x["filingDate"], reverse=True)
    downloaded = []
    counts: dict[str, int] = {}

    for f in all_filings:
        form = f["form"]
        counts.setdefault(form, 0)
        if counts[form] >= max_per_type:
            continue

        period = f["filingDate"][:7].replace("-", "")   # YYYYMM
        fname = f"{ticker}_{form.replace('-', '')}_{period}.html"
        out_path = FILING_DIR / fname

        if out_path.exists():
            log.info(f"[HTML] {fname}: cache hit")
        else:
            url = _build_filing_url(cik_raw, f["accessionNumber"], f["primaryDocument"])
            try:
                resp = _get(url)
                out_path.write_bytes(resp.content)
                log.info(f"[HTML] saved {fname} ({len(resp.content)//1024} KB)")
            except Exception as e:
                log.warning(f"[HTML] {fname}: failed ({e}), skipping")
                continue

        counts[form] += 1
        downloaded.append({
            "ticker": ticker,
            "form": form,
            "filing_date": f["filingDate"],
            "period": period,
            "file": str(out_path),
            "accession": f["accessionNumber"],
        })

    log.info(f"[HTML] {ticker}: {len(downloaded)} filings ready")
    return downloaded


# ── Main entry point ───────────────────────────────────────────────────────

def download_all() -> dict[str, list[dict]]:
    """Download XBRL facts + HTML filings for all configured companies."""
    all_meta: dict[str, list[dict]] = {}
    for ticker in COMPANIES:
        log.info(f"=== {ticker} ===")
        download_xbrl_facts(ticker)
        meta = download_filings_html(ticker, max_per_type=4)
        all_meta[ticker] = meta
    return all_meta


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    download_all()
