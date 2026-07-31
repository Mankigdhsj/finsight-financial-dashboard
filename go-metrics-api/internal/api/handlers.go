// Package api exposes FinSight's computed metrics over HTTP. It's the
// serving layer: computation stays in Python (src/metrics/calculator.py),
// this only indexes and returns the already-derived numbers, which is
// where Go's low per-request overhead and straightforward concurrency
// model earn their keep over re-hosting it in Streamlit/Python.
package api

import (
	"encoding/json"
	"log/slog"
	"net/http"
	"strconv"

	"finsight-metrics-api/internal/store"
)

type Server struct {
	store  *store.Store
	logger *slog.Logger
}

func NewServer(s *store.Store, logger *slog.Logger) *Server {
	return &Server{store: s, logger: logger}
}

func (s *Server) Routes() http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("GET /healthz", s.handleHealth)
	mux.HandleFunc("GET /api/v1/companies", s.handleCompanies)
	mux.HandleFunc("GET /api/v1/metrics", s.handleListMetrics)
	mux.HandleFunc("GET /api/v1/metrics/{ticker}", s.handleTickerMetrics)
	mux.HandleFunc("GET /api/v1/metrics/{ticker}/{year}", s.handleTickerYearMetric)
	mux.HandleFunc("POST /admin/reload", s.handleReload)

	return chain(s.logger, mux)
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) handleCompanies(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"tickers": s.store.Tickers()})
}

func (s *Server) handleListMetrics(w http.ResponseWriter, r *http.Request) {
	if ticker := r.URL.Query().Get("ticker"); ticker != "" {
		rows, ok := s.store.ByTicker(ticker)
		if !ok {
			writeError(w, http.StatusNotFound, "unknown ticker: "+ticker)
			return
		}
		writeJSON(w, http.StatusOK, rows)
		return
	}
	writeJSON(w, http.StatusOK, s.store.All())
}

func (s *Server) handleTickerMetrics(w http.ResponseWriter, r *http.Request) {
	ticker := r.PathValue("ticker")
	rows, ok := s.store.ByTicker(ticker)
	if !ok {
		writeError(w, http.StatusNotFound, "unknown ticker: "+ticker)
		return
	}
	writeJSON(w, http.StatusOK, rows)
}

func (s *Server) handleTickerYearMetric(w http.ResponseWriter, r *http.Request) {
	ticker := r.PathValue("ticker")
	year, err := strconv.Atoi(r.PathValue("year"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "year must be an integer")
		return
	}

	m, ok := s.store.ByTickerYear(ticker, year)
	if !ok {
		writeError(w, http.StatusNotFound, "no data for "+ticker+" fiscal year "+r.PathValue("year"))
		return
	}
	writeJSON(w, http.StatusOK, m)
}

// handleReload re-reads the export file from disk. In production this would
// sit behind auth (or be replaced by a file-watcher); here it demonstrates
// the atomic-swap reload path without needing the server restarted whenever
// scripts/export_metrics.py produces a fresh export.
func (s *Server) handleReload(w http.ResponseWriter, r *http.Request) {
	if err := s.store.Reload(); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "reloaded"})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}
