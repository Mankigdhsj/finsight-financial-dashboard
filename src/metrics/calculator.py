"""
Financial metrics calculator.

All figures come from SEC EDGAR XBRL data (data/xbrl/<ticker>.json),
making every number 100% traceable to a specific SEC filing accession.

Derived metrics computed here (with formula shown in metadata):
  • revenue_growth_yoy   = (rev_t - rev_t-1) / rev_t-1
  • gross_margin         = gross_profit / revenue
  • operating_margin     = operating_income / revenue
  • net_margin           = net_income / revenue
  • fcf                  = operating_cf - capex
  • fcf_margin           = fcf / revenue
  • debt_to_equity       = long_term_debt / stockholders_equity
  • rd_pct_revenue       = rd_expense / revenue
  • revenue_cagr_2y      = (rev_t / rev_t-2)^(1/2) - 1
"""

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

from src.config import COMPANIES, XBRL_METRICS, XBRL_DIR, FILING_YEARS

log = logging.getLogger(__name__)


# ── XBRL extraction ────────────────────────────────────────────────────────

def _load_xbrl(ticker: str) -> dict:
    path = XBRL_DIR / f"{ticker}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"XBRL data not found for {ticker}. Run scripts/ingest.py first."
        )
    return json.loads(path.read_text())


def _extract_annual_series(
    facts: dict,
    metric_key: str,
) -> list[dict]:
    """
    Extract annual (FY) data points for *metric_key* from the XBRL facts dict.
    Tries tags in priority order until one returns data.

    Returns list of:
        {fy, val, accn, filed, form, unit, tag_used}
    """
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    tags = XBRL_METRICS.get(metric_key, [])

    for tag in tags:
        if tag not in us_gaap:
            continue
        units = us_gaap[tag].get("units", {})
        # Prefer USD; fall back to shares for EPS
        usd_data = units.get("USD", units.get("USD/shares", units.get("shares", [])))
        if not usd_data:
            continue

        # Filter to annual 10-K filings only, deduplicate by fy
        annual: dict[int, dict] = {}
        for entry in usd_data:
            if entry.get("form") not in ("10-K",):
                continue
            fy = entry.get("fy")
            if not fy or fy not in FILING_YEARS:
                continue
            # Keep the most recently filed entry per FY
            if fy not in annual or entry.get("filed", "") > annual[fy].get("filed", ""):
                annual[fy] = {
                    "fy":      fy,
                    "val":     entry["val"],
                    "accn":    entry.get("accn", ""),
                    "filed":   entry.get("filed", ""),
                    "form":    entry.get("form", "10-K"),
                    "unit":    "USD" if "USD" in units else list(units.keys())[0],
                    "tag_used": tag,
                }
        if annual:
            return sorted(annual.values(), key=lambda x: x["fy"])

    log.warning(f"No annual data found for metric '{metric_key}' (tried: {tags})")
    return []


def _extract_quarterly_series(
    facts: dict,
    metric_key: str,
) -> list[dict]:
    """Extract quarterly (10-Q + 10-K) data for charts."""
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    tags = XBRL_METRICS.get(metric_key, [])

    for tag in tags:
        if tag not in us_gaap:
            continue
        units = us_gaap[tag].get("units", {})
        usd_data = units.get("USD", units.get("USD/shares", []))
        if not usd_data:
            continue

        rows = []
        for entry in usd_data:
            if entry.get("form") not in ("10-K", "10-Q"):
                continue
            fy = entry.get("fy")
            fp = entry.get("fp", "")
            end = entry.get("end", "")
            if not fy or fy not in FILING_YEARS:
                continue
            rows.append({
                "fy":    fy,
                "fp":    fp,
                "end":   end,
                "val":   entry["val"],
                "accn":  entry.get("accn", ""),
                "filed": entry.get("filed", ""),
                "form":  entry.get("form", ""),
                "tag_used": tag,
            })
        if rows:
            return sorted(rows, key=lambda x: x["end"])

    return []


# ── Metrics computation ────────────────────────────────────────────────────

def compute_annual_metrics(ticker: str) -> pd.DataFrame:
    """
    Return a DataFrame indexed by fiscal year with all derived metrics.
    Every cell is traceable to a specific XBRL tag + accession number.
    """
    facts = _load_xbrl(ticker)

    raw: dict[str, list[dict]] = {}
    for metric_key in XBRL_METRICS:
        raw[metric_key] = _extract_annual_series(facts, metric_key)

    # Build a fy → {metric: row} index
    fy_data: dict[int, dict] = {fy: {"fy": fy} for fy in FILING_YEARS}
    accessions: dict[int, dict] = {fy: {} for fy in FILING_YEARS}

    for metric_key, rows in raw.items():
        for row in rows:
            fy = row["fy"]
            if fy in fy_data:
                fy_data[fy][metric_key] = row["val"]
                accessions[fy][metric_key] = {
                    "accn": row["accn"],
                    "tag":  row["tag_used"],
                    "filed": row["filed"],
                }

    records = []
    sorted_fys = sorted(fy_data)
    prev_rev = None

    for fy in sorted_fys:
        d = fy_data[fy]
        rev = d.get("revenue")
        gp  = d.get("gross_profit")
        oi  = d.get("operating_income")
        ni  = d.get("net_income")
        ocf = d.get("operating_cf")
        cx  = d.get("capex")
        ltd = d.get("long_term_debt")
        eq  = d.get("stockholders_equity")
        rd  = d.get("rd_expense")

        # Derived metrics (with None-safety)
        def pct(num, den):
            try: return round(num / den * 100, 2)
            except: return None

        def div(num, den):
            try: return round(num / den, 4)
            except: return None

        fcf = (ocf - cx) if (ocf is not None and cx is not None) else None

        rev_growth = None
        if rev is not None and prev_rev is not None and prev_rev != 0:
            rev_growth = round((rev - prev_rev) / prev_rev * 100, 2)

        records.append({
            "ticker":            ticker,
            "company":           COMPANIES[ticker]["name"],
            "fiscal_year":       fy,
            # Raw figures (USD)
            "revenue":           rev,
            "gross_profit":      gp,
            "operating_income":  oi,
            "net_income":        ni,
            "operating_cf":      ocf,
            "capex":             cx,
            "fcf":               fcf,
            "long_term_debt":    ltd,
            "stockholders_equity": eq,
            "rd_expense":        rd,
            # Derived metrics
            "gross_margin_pct":     pct(gp, rev),
            "operating_margin_pct": pct(oi, rev),
            "net_margin_pct":       pct(ni, rev),
            "fcf_margin_pct":       pct(fcf, rev),
            "debt_to_equity":       div(ltd, eq),
            "rd_pct_revenue":       pct(rd, rev),
            "revenue_growth_yoy_pct": rev_growth,
        })
        prev_rev = rev

    df = pd.DataFrame(records)

    # 2-year CAGR (requires at least 2 years of data)
    if len(df) >= 2:
        r0 = df.iloc[0]["revenue"]
        rn = df.iloc[-1]["revenue"]
        n  = len(df) - 1
        try:
            cagr = round(((rn / r0) ** (1 / n) - 1) * 100, 2)
            df["revenue_cagr_2y_pct"] = cagr   # scalar broadcast
        except Exception:
            df["revenue_cagr_2y_pct"] = None
    else:
        df["revenue_cagr_2y_pct"] = None

    df["_accessions"] = [accessions[fy] for fy in sorted_fys]
    log.info(f"Computed metrics for {ticker}: {len(df)} fiscal years")
    return df


def compute_all_metrics() -> pd.DataFrame:
    """
    Compute and concatenate annual metrics for all companies.
    Returns a single DataFrame with ticker + fiscal_year as composite key.
    """
    frames = []
    for ticker in COMPANIES:
        try:
            frames.append(compute_annual_metrics(ticker))
        except FileNotFoundError as e:
            log.warning(str(e))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def get_quarterly_revenue(ticker: str) -> pd.DataFrame:
    """Return quarterly revenue series for trend charts."""
    facts = _load_xbrl(ticker)
    rows = _extract_quarterly_series(facts, "revenue")
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["period"] = df["end"]
    df["revenue_bn"] = df["val"] / 1e9
    df["ticker"] = ticker
    df["company"] = COMPANIES[ticker]["name"]
    return df[["ticker", "company", "period", "fy", "fp", "revenue_bn", "accn"]].drop_duplicates("period")
