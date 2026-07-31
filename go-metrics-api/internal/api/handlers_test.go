package api

import (
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"finsight-metrics-api/internal/store"
)

func testServer(t *testing.T) *Server {
	t.Helper()
	fixture := `[
		{"ticker":"MSFT","company":"Microsoft","fiscal_year":2023,"revenue":168088000000},
		{"ticker":"MSFT","company":"Microsoft","fiscal_year":2022,"revenue":143015000000},
		{"ticker":"GOOGL","company":"Alphabet","fiscal_year":2023,"gross_profit":null}
	]`
	path := filepath.Join(t.TempDir(), "metrics.json")
	if err := os.WriteFile(path, []byte(fixture), 0o644); err != nil {
		t.Fatalf("write fixture: %v", err)
	}

	st, err := store.New(path)
	if err != nil {
		t.Fatalf("store.New: %v", err)
	}
	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	return NewServer(st, logger)
}

func decode[T any](t *testing.T, body io.Reader) T {
	t.Helper()
	var v T
	if err := json.NewDecoder(body).Decode(&v); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	return v
}

func TestHandleHealth(t *testing.T) {
	srv := testServer(t)
	rr := httptest.NewRecorder()
	srv.Routes().ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/healthz", nil))

	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rr.Code)
	}
}

func TestHandleTickerMetrics(t *testing.T) {
	srv := testServer(t)
	rr := httptest.NewRecorder()
	srv.Routes().ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/v1/metrics/MSFT", nil))

	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200, body=%s", rr.Code, rr.Body.String())
	}
	rows := decode[[]store.Metric](t, rr.Body)
	if len(rows) != 2 {
		t.Fatalf("got %d rows, want 2", len(rows))
	}
	if rows[0].FiscalYear != 2022 || rows[1].FiscalYear != 2023 {
		t.Errorf("rows not sorted oldest-first: %+v", rows)
	}
}

func TestHandleTickerMetricsUnknown(t *testing.T) {
	srv := testServer(t)
	rr := httptest.NewRecorder()
	srv.Routes().ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/v1/metrics/AAPL", nil))

	if rr.Code != http.StatusNotFound {
		t.Fatalf("status = %d, want 404", rr.Code)
	}
}

func TestHandleTickerYearMetric(t *testing.T) {
	srv := testServer(t)
	rr := httptest.NewRecorder()
	srv.Routes().ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/v1/metrics/MSFT/2023", nil))

	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rr.Code)
	}
	m := decode[store.Metric](t, rr.Body)
	if m.Revenue == nil || *m.Revenue != 168088000000 {
		t.Errorf("revenue = %v, want 168088000000", m.Revenue)
	}
}

func TestHandleTickerYearMetricBadYear(t *testing.T) {
	srv := testServer(t)
	rr := httptest.NewRecorder()
	srv.Routes().ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/v1/metrics/MSFT/not-a-year", nil))

	if rr.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", rr.Code)
	}
}

func TestHandleListMetricsFilterByTicker(t *testing.T) {
	srv := testServer(t)
	rr := httptest.NewRecorder()
	srv.Routes().ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/v1/metrics?ticker=GOOGL", nil))

	rows := decode[[]store.Metric](t, rr.Body)
	if len(rows) != 1 || rows[0].GrossProfit != nil {
		t.Errorf("expected 1 GOOGL row with nil GrossProfit, got %+v", rows)
	}
}

func TestHandleReload(t *testing.T) {
	srv := testServer(t)
	rr := httptest.NewRecorder()
	srv.Routes().ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/admin/reload", nil))

	if rr.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rr.Code)
	}
}
