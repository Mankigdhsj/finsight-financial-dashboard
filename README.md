# FinSight — Comparative Financial Analysis Dashboard

**Companies**: Microsoft (MSFT) · Alphabet/Google (GOOGL) · Meta Platforms (META)  
**Data source**: SEC EDGAR (XBRL company facts API + HTML 10-K/10-Q filings)  
**Stack**: Streamlit · LangGraph · LangChain · ChromaDB · Groq (llama3-8b) · sentence-transformers

---

## Quick Start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set your Groq API key

```bash
cp .env.example .env
# Edit .env and paste your key from https://console.groq.com (free tier)
```

### 3. Ingest filings (one-time)

```bash
python scripts/ingest.py
```

This will:
- Download XBRL structured data for MSFT, GOOGL, META from `data.sec.gov`
- Download ~12 HTML 10-K/10-Q filings from `sec.gov`
- Parse and chunk them (~5–15 min depending on network)
- Embed with `all-MiniLM-L6-v2` and store in ChromaDB

### 4. Run the dashboard

```bash
streamlit run app.py
```

### 5. (Optional) Run evaluation

```bash
python scripts/ingest.py --eval
```

---

## Document Sources (SEC EDGAR — public)

All filings obtained from SEC EDGAR at `https://www.sec.gov/`:

| Company | Form  | Fiscal Year | Accession (example)       |
|---------|-------|-------------|---------------------------|
| MSFT    | 10-K  | FY2024      | 0000789019-24-000066      |
| MSFT    | 10-K  | FY2023      | 0000789019-23-000071      |
| MSFT    | 10-Q  | Q3 FY2024   | 0000789019-24-000035      |
| GOOGL   | 10-K  | FY2023      | 0001652044-24-000022      |
| GOOGL   | 10-K  | FY2022      | 0001652044-23-000016      |
| GOOGL   | 10-Q  | Q3 2023     | 0001652044-23-000075      |
| META    | 10-K  | FY2023      | 0001326801-24-000012      |
| META    | 10-K  | FY2022      | 0001326801-23-000013      |
| META    | 10-Q  | Q3 2023     | 0001326801-23-000083      |

Exact accessions per metric are shown in the **Metrics Table** page of the dashboard.

---

## Architecture

```
SEC EDGAR
  ├── XBRL company facts API  →  Structured financials (all numbers)
  └── HTML 10-K/10-Q filings  →  Full text for RAG

Ingestion pipeline (scripts/ingest.py)
  edgar_downloader.py  →  parser.py  →  vector_store.py (ChromaDB)

Dashboard (app.py — Streamlit)
  ├── Overview: metric cards + Plotly charts
  ├── Metrics Table: derived metrics with formula reference
  ├── RAG Chatbot: LangGraph agent
  │     query_rewriter → retriever → answerable_check
  │       → answer_generator → self_verifier
  └── Evaluation: correctness / citation / hallucination report

Metrics API (go-metrics-api/ — Go)
  scripts/export_metrics.py  →  data/metrics_export.json  →  Go service
  Low-latency REST layer over the same computed metrics (see go-metrics-api/README.md)
```

**Why two data channels?**  
XBRL data is machine-readable and 100% reliable for numbers. HTML filings
contain the qualitative MD&A and risk factor narratives that XBRL doesn't tag.
The agent uses XBRL-derived metrics for all charts and the table, and HTML
chunks for the chatbot — no number in the dashboard is estimated from free text.

## Design Choices

- **Groq llama3-8b**: Free tier, fast, sufficient quality for financial Q&A over grounded context.
- **sentence-transformers (all-MiniLM-L6-v2)**: Local embeddings, zero cost, no data leaves the machine.
- **ChromaDB**: Simple persistent vector store, no infrastructure required.
- **LangGraph over plain LangChain**: Explicit state machine makes retry/verification logic readable and testable.
- **XBRL-first for numbers**: Eliminates the hardest failure mode (LLM hallucinating financial figures).
