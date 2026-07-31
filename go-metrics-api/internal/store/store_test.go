package store

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

func f(v float64) *float64 { return &v }

func writeFixture(t *testing.T, records []Metric) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "metrics.json")
	raw, err := json.Marshal(records)
	if err != nil {
		t.Fatalf("marshal fixture: %v", err)
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatalf("write fixture: %v", err)
	}
	return path
}

func TestByTickerYear(t *testing.T) {
	path := writeFixture(t, []Metric{
		{Ticker: "MSFT", Company: "Microsoft", FiscalYear: 2023, Revenue: f(168088000000)},
		{Ticker: "MSFT", Company: "Microsoft", FiscalYear: 2022, Revenue: f(143015000000)},
		{Ticker: "GOOGL", Company: "Alphabet", FiscalYear: 2023, GrossProfit: nil}, // untagged in source data
	})

	s, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	got, ok := s.ByTickerYear("MSFT", 2023)
	if !ok {
		t.Fatal("expected MSFT/2023 to be found")
	}
	if got.Revenue == nil || *got.Revenue != 168088000000 {
		t.Errorf("revenue = %v, want 168088000000", got.Revenue)
	}

	googl, ok := s.ByTickerYear("GOOGL", 2023)
	if !ok {
		t.Fatal("expected GOOGL/2023 to be found")
	}
	if googl.GrossProfit != nil {
		t.Errorf("expected nil GrossProfit for GOOGL (untagged in XBRL), got %v", *googl.GrossProfit)
	}

	if _, ok := s.ByTickerYear("MSFT", 1999); ok {
		t.Error("expected missing fiscal year to return ok=false")
	}
}

func TestByTickerIsSortedByFiscalYear(t *testing.T) {
	path := writeFixture(t, []Metric{
		{Ticker: "MSFT", FiscalYear: 2024},
		{Ticker: "MSFT", FiscalYear: 2022},
		{Ticker: "MSFT", FiscalYear: 2023},
	})
	s, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	rows, ok := s.ByTicker("MSFT")
	if !ok || len(rows) != 3 {
		t.Fatalf("ByTicker(MSFT) = %v, %v", rows, ok)
	}
	for i := 1; i < len(rows); i++ {
		if rows[i-1].FiscalYear > rows[i].FiscalYear {
			t.Errorf("rows not sorted: %d before %d", rows[i-1].FiscalYear, rows[i].FiscalYear)
		}
	}
}

func TestReloadIsConcurrencySafe(t *testing.T) {
	path := writeFixture(t, []Metric{{Ticker: "MSFT", FiscalYear: 2023}})
	s, err := New(path)
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	var wg sync.WaitGroup
	// Readers hammer the store while a writer repeatedly reloads it; run
	// with -race to prove the atomic snapshot swap has no data races.
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			s.All()
			s.Tickers()
			_, _ = s.ByTickerYear("MSFT", 2023)
		}()
	}
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := s.Reload(); err != nil {
				t.Errorf("Reload: %v", err)
			}
		}()
	}
	wg.Wait()
}

func TestNewMissingFile(t *testing.T) {
	if _, err := New(filepath.Join(t.TempDir(), "does-not-exist.json")); err == nil {
		t.Fatal("expected error for missing file")
	}
}
