"""
Ingestion pipeline — run this once before launching the dashboard.

Steps:
  1. Download XBRL company facts for MSFT, GOOGL, META  (→ data/xbrl/)
  2. Download HTML 10-K/10-Q filings                    (→ data/filings/)
  3. Parse + chunk HTML filings
  4. Embed chunks and store in ChromaDB                  (→ data/chroma_db/)
  5. [optional --eval] Run evaluation suite

Usage:
    python scripts/ingest.py          # ingest only
    python scripts/ingest.py --eval   # ingest + evaluate
    python scripts/ingest.py --skip-download  # re-embed existing files only
"""

import sys
import logging
import argparse
from pathlib import Path

# Make src importable from scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ingest")


def main():
    parser = argparse.ArgumentParser(description="Ingest SEC filings into vector store")
    parser.add_argument("--eval",           action="store_true", help="Run evaluation after ingestion")
    parser.add_argument("--skip-download",  action="store_true", help="Skip downloading; re-embed existing files")
    args = parser.parse_args()

    # ── Step 1 & 2: Download ──────────────────────────────────────────
    if not args.skip_download:
        log.info("=== Step 1/4: Downloading XBRL facts ===")
        from src.ingestion.edgar_downloader import download_all
        all_meta = download_all()
    else:
        log.info("Skipping download; scanning existing files…")
        from src.config import FILING_DIR, COMPANIES
        all_meta = {}
        for f in FILING_DIR.glob("*.html"):
            parts = f.stem.split("_")
            if len(parts) >= 3:
                ticker = parts[0]
                form   = parts[1]          # e.g. "10K"
                period = parts[2]
                all_meta.setdefault(ticker, []).append({
                    "ticker":      ticker,
                    "form":        form.replace("10K","10-K").replace("10Q","10-Q"),
                    "filing_date": f"{period[:4]}-{period[4:6]}-01",
                    "period":      period,
                    "file":        str(f),
                    "accession":   "unknown",
                })

    # Flatten
    all_filing_meta = [m for mlist in all_meta.values() for m in mlist]
    log.info(f"Total filings to process: {len(all_filing_meta)}")

    # ── Step 3: Parse ─────────────────────────────────────────────────
    log.info("=== Step 2/4: Parsing HTML filings ===")
    from src.ingestion.parser import parse_all_filings
    docs = parse_all_filings(all_filing_meta)
    log.info(f"Total document chunks: {len(docs)}")

    # ── Step 4: Embed & store ─────────────────────────────────────────
    log.info("=== Step 3/4: Embedding and storing in ChromaDB ===")
    from src.rag.vector_store import ingest_documents
    n = ingest_documents(docs)
    log.info(f"Ingested {n} chunks into ChromaDB")

    # ── Step 5: Metrics check ─────────────────────────────────────────
    log.info("=== Step 4/4: Computing financial metrics ===")
    try:
        from src.metrics.calculator import compute_all_metrics
        df = compute_all_metrics()
        log.info(f"Metrics computed for {df['ticker'].nunique()} companies, "
                 f"{df['fiscal_year'].nunique()} fiscal years")
    except Exception as e:
        log.warning(f"Metrics computation failed: {e}")

    # ── Optional: Evaluation ──────────────────────────────────────────
    if args.eval:
        log.info("=== Running evaluation suite ===")
        try:
            from src.evaluation.evaluator import run_evaluation
            results = run_evaluation()
            s = results["summary"]
            log.info(
                f"Evaluation done: correctness={s['correctness_pct']}%, "
                f"citation_accuracy={s['citation_accuracy_pct']}%, "
                f"hallucination_rate={s['hallucination_rate_pct']}%"
            )
        except Exception as e:
            log.error(f"Evaluation failed: {e}")

    log.info("✅ Ingestion complete. Run: streamlit run app.py")


if __name__ == "__main__":
    main()
