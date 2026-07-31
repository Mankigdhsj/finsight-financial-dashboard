"""
Export computed financial metrics to JSON for the Go metrics-api service.

Reuses src/metrics/calculator.py so the Go service and the Streamlit
dashboard always derive numbers from the exact same computation, instead
of duplicating the XBRL parsing/derivation logic in Go.

Usage:
    python scripts/export_metrics.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics.calculator import compute_all_metrics
from src.config import DATA_DIR

OUTPUT_PATH = DATA_DIR / "metrics_export.json"


def main() -> None:
    df = compute_all_metrics()
    if df.empty:
        raise SystemExit("No metrics computed — run scripts/ingest.py first.")

    df = df.drop(columns=["_accessions"])
    records = json.loads(df.to_json(orient="records"))

    OUTPUT_PATH.write_text(json.dumps(records, indent=2))
    print(f"Wrote {len(records)} records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
