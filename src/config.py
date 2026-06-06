"""
Central configuration: companies, XBRL metric mappings, and paths.
"""
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
FILING_DIR = DATA_DIR / "filings"
XBRL_DIR   = DATA_DIR / "xbrl"
CHROMA_DIR = DATA_DIR / "chroma_db"

for d in [FILING_DIR, XBRL_DIR, CHROMA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Companies ──────────────────────────────────────────────────────────────
COMPANIES: dict[str, dict] = {
    "MSFT": {
        "name": "Microsoft",
        "cik": "0000789019",
        "fiscal_year_end_month": 6,   # June
        "color": "#00A4EF",
    },
    "GOOGL": {
        "name": "Alphabet (Google)",
        "cik": "0001652044",
        "fiscal_year_end_month": 12,  # December
        "color": "#4285F4",
    },
    "META": {
        "name": "Meta Platforms",
        "cik": "0001326801",
        "fiscal_year_end_month": 12,  # December
        "color": "#0866FF",
    },
}

# ── Filing scope ───────────────────────────────────────────────────────────
FILING_TYPES = ["10-K", "10-Q"]
FILING_YEARS = [2022, 2023, 2024]     # fiscal years to include

# ── XBRL metric tags (in priority order per metric) ───────────────────────
XBRL_METRICS: dict[str, list[str]] = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
    ],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "eps_diluted": ["EarningsPerShareDiluted"],
    "operating_cf": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsForCapitalExpenditures",
    ],
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsAndShortTermInvestments",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
    "long_term_debt": [
        "LongTermDebtNoncurrent",
        "LongTermDebt",
        "LongTermNotesPayable",
    ],
    "stockholders_equity": [
        "StockholdersEquity",
        "StockholdersEquityAttributableToParent",
    ],
    "rd_expense": ["ResearchAndDevelopmentExpense"],
    "total_assets": ["Assets"],
}

# ── LLM config ────────────────────────────────────────────────────────────
GROQ_MODEL      = "llama-3.1-8b-instant"
EMBED_MODEL     = "all-MiniLM-L6-v2"
CHUNK_SIZE      = 1000
CHUNK_OVERLAP   = 200
RETRIEVAL_TOP_K = 6

# ── SEC EDGAR headers (required by SEC) ───────────────────────────────────
SEC_HEADERS = {
    "User-Agent": "FinancialDashboard research@example.com",
    "Accept-Encoding": "gzip, deflate",
}
