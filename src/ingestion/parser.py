"""
HTML filing parser + chunker.

Pipeline:
  raw HTML  →  BeautifulSoup  →  section-tagged plain text
            →  RecursiveCharacterTextSplitter
            →  List[Document] with rich metadata
"""

import re
import logging
from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_SIZE, CHUNK_OVERLAP

log = logging.getLogger(__name__)

# Known 10-K/10-Q section headers (case-insensitive prefix match)
SECTION_PATTERNS: list[tuple[str, str]] = [
    (r"item\s*1[^a-z].*business",              "business"),
    (r"item\s*1a.*risk factors",               "risk_factors"),
    (r"item\s*7[^a-z].*management.*discussion", "mda"),
    (r"item\s*7a.*quantitative.*market risk",  "market_risk"),
    (r"item\s*8[^a-z].*financial statements",  "financial_statements"),
    (r"item\s*9[^a-z].*disagreements",         "disagreements"),
    (r"consolidated statements? of (income|operations|earnings)", "income_statement"),
    (r"consolidated balance sheets?",          "balance_sheet"),
    (r"consolidated statements? of cash flows?","cash_flow"),
    (r"notes? to (consolidated )?financial statements?", "notes"),
]


def _detect_section(text: str) -> str:
    t = text.lower().strip()
    for pattern, label in SECTION_PATTERNS:
        if re.search(pattern, t):
            return label
    return "general"


def _clean_text(text: str) -> str:
    """Collapse whitespace, strip boilerplate non-text."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text.strip()


def parse_html_filing(
    file_path: str,
    ticker: str,
    form: str,
    filing_date: str,
    accession: str,
) -> list[Document]:
    """
    Parse one HTML filing into a list of LangChain Documents.

    Each Document has metadata:
        ticker, company_name, form, filing_date, fiscal_year, section,
        source_file, accession, chunk_index
    """
    path = Path(file_path)
    if not path.exists():
        log.warning(f"File not found: {file_path}")
        return []

    raw = path.read_bytes()
    soup = BeautifulSoup(raw, "lxml")

    # Remove script/style/ix tags (XBRL inline tags)
    for tag in soup(["script", "style", "ix:header", "ix:hidden"]):
        tag.decompose()

    # Try to extract meaningful sections by walking top-level elements
    sections: list[tuple[str, str]] = []   # (section_label, text)
    current_section = "general"
    buffer: list[str] = []

    for elem in soup.find_all(["p", "div", "h1", "h2", "h3", "h4", "table", "tr"]):
        text = _clean_text(elem.get_text(separator=" "))
        if not text or len(text) < 20:
            continue

        # Detect section transitions on short heading-like text
        if len(text) < 200:
            detected = _detect_section(text)
            if detected != "general":
                if buffer:
                    sections.append((current_section, " ".join(buffer)))
                    buffer = []
                current_section = detected

        buffer.append(text)
        if len(" ".join(buffer)) > 8000:          # flush large buffers
            sections.append((current_section, " ".join(buffer)))
            buffer = []

    if buffer:
        sections.append((current_section, " ".join(buffer)))

    if not sections:
        # Fallback: dump all text
        all_text = _clean_text(soup.get_text(separator=" "))
        sections = [("general", all_text)]

    # Chunk each section
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    fiscal_year = _infer_fiscal_year(filing_date, form)
    from src.config import COMPANIES
    company_name = COMPANIES.get(ticker, {}).get("name", ticker)

    docs: list[Document] = []
    chunk_idx = 0
    for section_label, section_text in sections:
        if len(section_text) < 50:
            continue
        chunks = splitter.split_text(section_text)
        for chunk in chunks:
            docs.append(Document(
                page_content=chunk,
                metadata={
                    "ticker":       ticker,
                    "company_name": company_name,
                    "form":         form,
                    "filing_date":  filing_date,
                    "fiscal_year":  fiscal_year,
                    "section":      section_label,
                    "source_file":  path.name,
                    "accession":    accession,
                    "chunk_index":  chunk_idx,
                },
            ))
            chunk_idx += 1

    log.info(f"Parsed {path.name}: {len(docs)} chunks across {len(sections)} sections")
    return docs


def _infer_fiscal_year(filing_date: str, form: str) -> str:
    """
    Best-effort fiscal year string from filing date.
    10-K filed 2024-07 → FY2024; 10-Q filed 2024-02 → Q2FY2024 etc.
    """
    try:
        year = int(filing_date[:4])
        month = int(filing_date[5:7])
    except Exception:
        return "unknown"

    if form == "10-K":
        return f"FY{year}"
    else:
        # Rough quarter mapping
        q = {1: "Q1", 2: "Q1", 3: "Q1",
             4: "Q2", 5: "Q2", 6: "Q2",
             7: "Q3", 8: "Q3", 9: "Q3",
             10: "Q4", 11: "Q4", 12: "Q4"}.get(month, "Q?")
        return f"{q}FY{year}"


def parse_all_filings(filing_meta_list: list[dict]) -> list[Document]:
    """Parse a list of filing metadata dicts into Documents."""
    all_docs: list[Document] = []
    for meta in filing_meta_list:
        docs = parse_html_filing(
            file_path=meta["file"],
            ticker=meta["ticker"],
            form=meta["form"],
            filing_date=meta["filing_date"],
            accession=meta["accession"],
        )
        all_docs.extend(docs)
    return all_docs
