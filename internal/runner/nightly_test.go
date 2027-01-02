package runner

import (
	"slices"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/dataset"
	"github.com/cristiangirlea/datagen/internal/recipe"
)

// nightlyChains is what generation of each kind lists in a manifest, written out rather than taken from chainFor.
var nightlyChains = map[string][]string{
	"record": {"complete", "schema"},
	"task":   {"complete", "schema", "scenario"},
	"qa":     {"complete", "schema", "grounded", "duplicate"},
}

// filterStats is the filters of these names over one accepted record.
func filterStats(names ...string) []dataset.FilterStat { return filterStatsOver(1, names...) }

func filterStatsOver(records int, names ...string) []dataset.FilterStat {
	var stats []dataset.FilterStat
	for _, name := range names {
		stats = append(stats, dataset.NewFilterStat(name, records, 0))
	}
	return stats
}

func TestGeneratedFiltersAreTheExactChain(t *testing.T) {
	for kind, chain := range nightlyChains {
		t.Run(kind, func(t *testing.T) {
			rec := &recipe.Recipe{Name: "synthetic", Kind: kind, Seed: 100}
			check := func(what string, want bool, names ...string) {
				t.Helper()
				if got := generatedFilters(filterStats(names...), rec); got != want {
					t.Errorf("%s %v: %t, want %t", what, names, got, want)
				}
			}
			check("the chain", true, chain...)
			check("empty", false)
			for i, name := range chain {
				check("one missing", false, slices.Delete(slices.Clone(chain), i, i+1)...)
				check("one twice", false, slices.Insert(slices.Clone(chain), i, name)...)
				other := slices.Clone(chain)
				other[i] = chain[(i+1)%len(chain)]
				check("one twice in the place of another", false, other...)
				other[i] = "redact"
				check("another in its place", false, other...)
				if i > 0 {
					swapped := slices.Clone(chain)
					swapped[i-1], swapped[i] = swapped[i], swapped[i-1]
					check("reordered", false, swapped...)
				}
			}
			for _, extra := range []string{"redact", "judge", ""} {
				check("one more at the end", false, append(slices.Clone(chain), extra)...)
				check("one more at the start", false, append([]string{extra}, chain...)...)
			}
			for other, names := range nightlyChains {
				if other != kind {
					check("the chain of "+other, false, names...)
				}
			}
			// The names are compared here; what the filters counted is acceptedRecords' to check.
			var idle []dataset.FilterStat
			for _, name := range chain {
				idle = append(idle, dataset.NewFilterStat(name, 0, 0))
			}
			if !generatedFilters(idle, rec) {
				t.Error("the chain of a dataset without records is refused")
			}
		})
	}
}

func TestNightlyPreflightHoldsEveryKindToItsChain(t *testing.T) {
	lines := map[string]string{"record": title(0), "task": `{"id":"a"}`, "qa": qaRecordLine(0)}
	const wrongChain = "previous nightly dataset lacks a filter, lists one twice or out of order"
	for kind, chain := range nightlyChains {
		reversed := slices.Clone(chain)
		slices.Reverse(reversed)
		// Every name in its place, but the last filter says it checked nothing.
		miscounted := filterStats(chain...)
		miscounted[len(chain)-1] = dataset.NewFilterStat(chain[len(chain)-1], 0, 0)
		for _, tc := range []struct {
			name    string
			filters []dataset.FilterStat
			want    string
		}{
			{"complete", filterStats(chain...), ""},
			{"empty", nil, wrongChain},
			{"incomplete", filterStats(chain[:len(chain)-1]...), wrongChain},
			{"reordered", filterStats(reversed...), wrongChain},
			{"duplicate", filterStats(append(slices.Clone(chain), chain[0])...), wrongChain},
			{"extra", filterStats(append(slices.Clone(chain), "redact")...), wrongChain},
			{"miscounted", miscounted, errFiltersDiffer.Error()},
		} {
			t.Run(kind+" "+tc.name, func(t *testing.T) {
				rec := &recipe.Recipe{Name: "synthetic", Kind: kind, Seed: 100}
				dir := diffDataset(t, diffManifest(kind, 1, tc.filters...), []string{lines[kind]})
				_, err := preflightPrevious(t.Context(), dir, rec)
				if tc.want == "" && err != nil || tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
					t.Fatalf("err = %v, want %q", err, tc.want)
				}
			})
		}
	}
}

func TestNightlyPreflightRefusesNonGeneration(t *testing.T) {
	rec := &recipe.Recipe{Name: "synthetic", Kind: "qa", Seed: 100}
	for _, tc := range []struct {
		name string
		edit func(*dataset.Manifest)
		want string
	}{
		{"generated", func(*dataset.Manifest) {}, ""},
		{"judged", func(m *dataset.Manifest) { m.Judge = diffJudge(hashOf("synthetic input"), instructionsSHA256) }, "not an unjudged, unbridged generation"},
		{"judged with other instructions", func(m *dataset.Manifest) {
			m.Judge = diffJudge(hashOf("synthetic input"), hashOf("other instructions"))
		}, "not an unjudged, unbridged generation"},
		{"bridged", func(m *dataset.Manifest) {
			m.Bridge = &dataset.BridgeInfo{Endpoint: "http://127.0.0.1:8083", RerankModel: "m", EmbedModel: "m"}
		}, "not an unjudged, unbridged generation"},
		{"redacted", func(m *dataset.Manifest) { m.Filters = append(m.Filters, dataset.NewFilterStat("redact", 1, 0)) }, "such as redaction"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := diffManifest("qa", 1, filterStats(nightlyChains["qa"]...)...)
			tc.edit(&m)
			dir := diffDataset(t, m, []string{qaRecordLine(0)})
			_, err := preflightPrevious(t.Context(), dir, rec)
			if tc.want == "" && err != nil || tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
				t.Fatalf("err = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestNightlyEndpointNames(t *testing.T) {
	for _, tc := range []struct {
		url     string
		allowed bool
	}{
		{"http://127.0.0.1:8081/v1", true},
		{"http://[::1]:8081/v1", true},
		{"http://localhost:8081/v1", true},
		{"http://host.k3d.internal:8081/v1", true},
		{"https://example.invalid/v1", false},
		{"http://localhost.example.invalid/v1", false},
		{"http://192.0.2.1/v1", false},
	} {
		if got := nightlyEndpoint(tc.url); got != tc.allowed {
			t.Errorf("%s: allowed %t, want %t", tc.url, got, tc.allowed)
		}
	}
}
