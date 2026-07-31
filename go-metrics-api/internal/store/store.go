// Package store loads FinSight's computed metrics (exported from the Python
// calculator via scripts/export_metrics.py) and serves them from memory.
package store

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"sync/atomic"
)

// Metric mirrors one record from data/metrics_export.json. Fields that can be
// legitimately absent in the source XBRL data (e.g. Alphabet and Meta don't
// tag GrossProfit) use pointers so "missing" round-trips as JSON null instead
// of being silently coerced to zero.
type Metric struct {
	Ticker     string `json:"ticker"`
	Company    string `json:"company"`
	FiscalYear int    `json:"fiscal_year"`

	Revenue            *float64 `json:"revenue"`
	GrossProfit        *float64 `json:"gross_profit"`
	OperatingIncome    *float64 `json:"operating_income"`
	NetIncome          *float64 `json:"net_income"`
	OperatingCF        *float64 `json:"operating_cf"`
	Capex              *float64 `json:"capex"`
	FCF                *float64 `json:"fcf"`
	LongTermDebt       *float64 `json:"long_term_debt"`
	StockholdersEquity *float64 `json:"stockholders_equity"`
	RDExpense          *float64 `json:"rd_expense"`

	GrossMarginPct       *float64 `json:"gross_margin_pct"`
	OperatingMarginPct   *float64 `json:"operating_margin_pct"`
	NetMarginPct         *float64 `json:"net_margin_pct"`
	FCFMarginPct         *float64 `json:"fcf_margin_pct"`
	DebtToEquity         *float64 `json:"debt_to_equity"`
	RDPctRevenue         *float64 `json:"rd_pct_revenue"`
	RevenueGrowthYoYPct  *float64 `json:"revenue_growth_yoy_pct"`
	RevenueCAGR2YPct     *float64 `json:"revenue_cagr_2y_pct"`
}

// snapshot is an immutable view of the loaded data. Reload builds a new one
// and swaps it in atomically, so concurrent readers never block on a reload
// and never observe a partially-updated index.
type snapshot struct {
	all      []Metric
	byTicker map[string][]Metric
	byKey    map[string]Metric // "TICKER:YEAR" -> Metric
}

func buildSnapshot(records []Metric) snapshot {
	byTicker := make(map[string][]Metric)
	byKey := make(map[string]Metric, len(records))

	for _, m := range records {
		byTicker[m.Ticker] = append(byTicker[m.Ticker], m)
		byKey[key(m.Ticker, m.FiscalYear)] = m
	}
	for _, rows := range byTicker {
		sort.Slice(rows, func(i, j int) bool { return rows[i].FiscalYear < rows[j].FiscalYear })
	}

	return snapshot{all: records, byTicker: byTicker, byKey: byKey}
}

func key(ticker string, year int) string {
	return fmt.Sprintf("%s:%d", ticker, year)
}

// Store is a concurrency-safe, in-memory index of Metric records.
type Store struct {
	path string
	snap atomic.Pointer[snapshot]
}

// New loads path once and returns a ready-to-use Store.
func New(path string) (*Store, error) {
	s := &Store{path: path}
	if err := s.Reload(); err != nil {
		return nil, err
	}
	return s, nil
}

// Reload re-reads the JSON file from disk and atomically swaps the index.
// Safe to call concurrently with reads (e.g. from an admin endpoint after
// scripts/export_metrics.py re-runs with fresh SEC data).
func (s *Store) Reload() error {
	raw, err := os.ReadFile(s.path)
	if err != nil {
		return fmt.Errorf("reading %s: %w", s.path, err)
	}

	var records []Metric
	if err := json.Unmarshal(raw, &records); err != nil {
		return fmt.Errorf("parsing %s: %w", s.path, err)
	}

	next := buildSnapshot(records)
	s.snap.Store(&next)
	return nil
}

// All returns every metric record, sorted by ticker then fiscal year.
func (s *Store) All() []Metric {
	snap := s.snap.Load()
	out := make([]Metric, len(snap.all))
	copy(out, snap.all)
	sort.Slice(out, func(i, j int) bool {
		if out[i].Ticker != out[j].Ticker {
			return out[i].Ticker < out[j].Ticker
		}
		return out[i].FiscalYear < out[j].FiscalYear
	})
	return out
}

// ByTicker returns all fiscal years for a ticker, oldest first. The second
// return value is false if the ticker is unknown.
func (s *Store) ByTicker(ticker string) ([]Metric, bool) {
	snap := s.snap.Load()
	rows, ok := snap.byTicker[ticker]
	return rows, ok
}

// ByTickerYear returns a single fiscal year's record for a ticker.
func (s *Store) ByTickerYear(ticker string, year int) (Metric, bool) {
	snap := s.snap.Load()
	m, ok := snap.byKey[key(ticker, year)]
	return m, ok
}

// Tickers returns the sorted set of tickers currently loaded.
func (s *Store) Tickers() []string {
	snap := s.snap.Load()
	out := make([]string, 0, len(snap.byTicker))
	for t := range snap.byTicker {
		out = append(out, t)
	}
	sort.Strings(out)
	return out
}
