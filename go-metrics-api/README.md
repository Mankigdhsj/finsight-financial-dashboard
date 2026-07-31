# FinSight Metrics API (Go)

A small Go HTTP service that serves FinSight's computed financial metrics —
the same numbers shown in the Streamlit dashboard's Overview and Metrics
Table pages, over a REST API.

## Why Go here

Computation stays in Python: `src/metrics/calculator.py` pulls XBRL tags,
handles missing data (e.g. Alphabet/Meta don't tag `GrossProfit`), and
derives margins/growth/CAGR. That logic is inherently pandas-shaped and
there's no reason to reimplement it.

Serving is a different problem: many concurrent, latency-sensitive reads of
data that changes rarely (once per SEC filing, not once per request). That's
a good fit for Go — a goroutine per request with no interpreter GIL, a
static binary with no runtime dependency, and a much smaller memory/startup
footprint than spinning up another Python process just to answer JSON
lookups. This mirrors the JD's "scalable model serving APIs using Python and
Go" split: Python for the ML/data-processing lifecycle, Go for the serving
edge in front of it.

## Architecture

```
scripts/export_metrics.py          (Python: reuses calculator.py)
        │  writes
        ▼
data/metrics_export.json
        │  loaded at startup, atomic.Pointer-swapped on reload
        ▼
internal/store   — concurrency-safe in-memory index (by ticker, by ticker+year)
        │
internal/api     — HTTP handlers + logging/recovery middleware
        │
cmd/server       — wiring, graceful shutdown
```

The store uses `atomic.Pointer[snapshot]` rather than a `sync.RWMutex`
around the maps: reads never block, and a reload builds a brand-new
snapshot and swaps it in with a single atomic store, so no reader ever sees
a half-updated index.

## Run it

From the repo root, after `python scripts/export_metrics.py` has produced
`data/metrics_export.json`:

```bash
cd go-metrics-api
go run ./cmd/server -data ../data/metrics_export.json -addr :8080
```

## Endpoints

| Method | Path                              | Description                          |
|--------|------------------------------------|---------------------------------------|
| GET    | `/healthz`                         | Liveness check                       |
| GET    | `/api/v1/companies`                | List loaded tickers                  |
| GET    | `/api/v1/metrics`                  | All records (optional `?ticker=`)    |
| GET    | `/api/v1/metrics/{ticker}`         | All fiscal years for a ticker        |
| GET    | `/api/v1/metrics/{ticker}/{year}`  | Single fiscal-year record            |
| POST   | `/admin/reload`                    | Re-read the export file from disk    |

Fields that are legitimately absent in the source XBRL data (e.g.
`gross_profit` for GOOGL/META) are typed as pointers, so they round-trip as
JSON `null` instead of being coerced to `0`.

## Tests

```bash
go test ./...
```

Covers store indexing/sorting, missing-ticker/year lookups, nullable-field
round-tripping, and concurrent reload safety (readers + reloaders running
against the store simultaneously).
