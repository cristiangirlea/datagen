package runner

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/dataset"
	"github.com/cristiangirlea/datagen/internal/recipe"
)

// diffManifest is the manifest of a synthetic dataset; the filters' rejects are the dataset's.
func diffManifest(kind string, records int, filters ...dataset.FilterStat) dataset.Manifest {
	m := dataset.Manifest{
		Recipe:   dataset.RecipeInfo{SHA256: hashOf("a recipe"), Name: "synthetic", Kind: kind},
		Endpoint: "http://127.0.0.1:8081/v1",
		Model:    dataset.ModelInfo{ID: "generator", FileSHA256: generatorSHA},
		Sampling: dataset.Sampling{MaxTokens: 64},
		Seed:     100,
		Filters:  filters,
	}
	if kind == "qa" {
		m.Model.Family = "family-a"
		m.Corpus = &dataset.CorpusInfo{SHA256: hashOf("a corpus"), Documents: 3}
	}
	rejected := 0
	for _, stat := range filters {
		rejected += stat.Rejected
	}
	m.Counts = dataset.Counts{Records: records, Accepted: records - rejected, Rejected: rejected}
	return m
}

// diffJudge is the judge of a synthetic judged dataset of that input, asked with these instructions.
func diffJudge(inputManifestSHA256, instructions string) *dataset.JudgeInfo {
	return &dataset.JudgeInfo{
		Endpoint: "http://127.0.0.1:8082/v1", Model: dataset.ModelInfo{ID: "judge", FileSHA256: judgeSHA, Family: "family-b"},
		Sampling: dataset.Sampling{MaxTokens: 256}, InstructionsSHA256: instructions, InputManifestSHA256: inputManifestSHA256,
	}
}

// diffDataset publishes these lines and rejects under the manifest, whatever it counts.
func diffDataset(t *testing.T, m dataset.Manifest, keep []string, rejects ...dataset.Reject) string {
	t.Helper()
	var lines strings.Builder
	for _, r := range rejects {
		lines.WriteString(rejectLine(t, r))
	}
	want := dataset.Expect{Recipe: m.Recipe.SHA256, Judged: m.Judge != nil, Judge: m.Judge}
	if m.Corpus != nil {
		want.Corpus = m.Corpus.SHA256
	}
	dir := filepath.Join(t.TempDir(), "dataset")
	craft(t, dir, want, m, keep, lines.String())
	return dir
}

// title is a record of a record dataset: its text must not reach a report or an error.
func title(n int) string { return `{"title":"` + marker + " " + strconv.Itoa(n) + `"}` }

func qaRecordLine(index int) string {
	return `{"index":` + strconv.Itoa(index) + `,"answerable":true,"question":"` + questionOf(index) + `"}`
}

func schemaReject(index int) dataset.Reject {
	return dataset.Reject{Index: index, Filter: "schema", Reason: marker, Raw: marker}
}

// twoRecords is a complete dataset of three records, the second of them rejected.
func twoRecords(t *testing.T) string {
	t.Helper()
	return diffDataset(t, diffManifest("record", 3, dataset.NewFilterStat("schema", 3, 1)), []string{title(0), title(2)}, schemaReject(1))
}

func mustDiff(t *testing.T, older, newer string) DiffReport {
	t.Helper()
	before := [2][3]string{files(t, older), files(t, newer)}
	report, err := Diff(t.Context(), DiffOptions{Old: older, New: newer})
	if err != nil {
		t.Fatal(err)
	}
	if after := [2][3]string{files(t, older), files(t, newer)}; after != before {
		t.Error("a dataset changed")
	}
	for _, dir := range []string{older, newer} {
		if got := entries(t, dir); !reflect.DeepEqual(got, datasetNames) {
			t.Errorf("a dataset directory holds %v", got)
		}
	}
	return report
}

func reportText(t *testing.T, report DiffReport) string {
	t.Helper()
	text, err := report.Text()
	if err != nil {
		t.Fatal(err)
	}
	quiet(t, "the report", string(text))
	return string(text)
}

func TestDiffMatchesRecordsByTheirIndexAndReportsStableJSON(t *testing.T) {
	older := diffDataset(t, diffManifest("record", 5, dataset.NewFilterStat("complete", 5, 0), dataset.NewFilterStat("schema", 5, 1)),
		[]string{title(0), title(1), title(2), title(4)}, schemaReject(3))
	m := diffManifest("record", 5, dataset.NewFilterStat("complete", 5, 0), dataset.NewFilterStat("schema", 5, 1))
	m.Recipe.SHA256 = hashOf("another recipe")
	m.Seed = 101
	m.Sampling.Temperature = new(float64)
	// Record 2 is rejected now and 3 is not: on the third line of each file are different records, not a changed one.
	newer := diffDataset(t, m, []string{title(0), title(11), title(3), title(4)}, schemaReject(2))

	want := `{
  "format": 1,
  "kind": "record",
  "identical": false,
  "old": {
    "manifest_sha256": "` + hashOf(files(t, older)[2]) + `",
    "recipe_sha256": "` + hashOf("a recipe") + `",
    "counts": {
      "records": 5,
      "accepted": 4,
      "rejected": 1
    }
  },
  "new": {
    "manifest_sha256": "` + hashOf(files(t, newer)[2]) + `",
    "recipe_sha256": "` + hashOf("another recipe") + `",
    "counts": {
      "records": 5,
      "accepted": 4,
      "rejected": 1
    }
  },
  "accepted": {
    "added": 1,
    "removed": 1,
    "changed": 1,
    "unchanged": 2
  },
  "recipe_differs": [
    "recipe.sha256"
  ],
  "provenance_differs": [
    "sampling.temperature",
    "seed"
  ],
  "results_differ": [
    "files.data.jsonl.sha256",
    "files.rejects.jsonl.sha256"
  ]
}
`
	for range 2 {
		if got := reportText(t, mustDiff(t, older, newer)); got != want {
			t.Errorf("got:\n%s\nwant:\n%s", got, want)
		}
	}
}

func TestDiffOfTheSameDatasetInTwoDirectories(t *testing.T) {
	report := mustDiff(t, twoRecords(t), twoRecords(t))
	if !report.Identical || report.Accepted != (AcceptedDiff{Unchanged: 2}) {
		t.Errorf("report %+v", report)
	}
	if text := reportText(t, report); !strings.Contains(text, `"recipe_differs": []`) || !strings.Contains(text, `"provenance_differs": []`) || !strings.Contains(text, `"results_differ": []`) {
		t.Errorf("a list with nothing in it is not empty: %s", text)
	}
}

func TestDiffMatchesTasksByTheirID(t *testing.T) {
	task := func(id, prompt string) string {
		return `{"id":"` + id + `","prompt":"` + marker + prompt + `","gate":["go test ./..."]}`
	}
	older := diffDataset(t, diffManifest("task", 3), []string{task("a", "1"), task("b", "1"), task("c", "1")})
	newer := diffDataset(t, diffManifest("task", 3), []string{task("x", "1"), task("a", "1"), task("c", "2")})
	report := mustDiff(t, older, newer)
	if report.Accepted != (AcceptedDiff{Added: 1, Removed: 1, Changed: 1, Unchanged: 1}) {
		t.Errorf("accepted %+v", report.Accepted)
	}
	reportText(t, report)
}

func TestDiffOfAGeneratedAndItsJudgedDataset(t *testing.T) {
	m := diffManifest("qa", 3, dataset.NewFilterStat("schema", 3, 0))
	older := diffDataset(t, m, []string{qaRecordLine(0), qaRecordLine(1), qaRecordLine(2)})
	m = diffManifest("qa", 3, dataset.NewFilterStat("schema", 3, 0), dataset.NewFilterStat("judge", 3, 1))
	m.Judge = diffJudge(hashOf(files(t, older)[2]), instructionsSHA256)
	newer := diffDataset(t, m, []string{qaRecordLine(0), qaRecordLine(2)},
		dataset.Reject{Index: 1, Filter: "judge", Reason: marker, Raw: qaRecordLine(1), JudgeReplies: []string{`{"reason":"r","supported":false}`}})
	report := mustDiff(t, older, newer)
	if report.Accepted != (AcceptedDiff{Removed: 1, Unchanged: 2}) {
		t.Errorf("accepted %+v", report.Accepted)
	}
	if len(report.RecipeDiffers) != 0 || !reflect.DeepEqual(report.ProvenanceDiffers, []string{"judge"}) {
		t.Errorf("recipe %v, provenance %v", report.RecipeDiffers, report.ProvenanceDiffers)
	}
	reportText(t, report)
}

func TestDiffNamesTheInstructionsOfTwoJudges(t *testing.T) {
	judgedWith := func(instructions string) string {
		m := diffManifest("qa", 2, dataset.NewFilterStat("schema", 2, 0), dataset.NewFilterStat("judge", 2, 0))
		m.Judge = diffJudge(hashOf("synthetic input"), instructions)
		return diffDataset(t, m, []string{qaRecordLine(0), qaRecordLine(1)})
	}
	current := judgedWith(instructionsSHA256)
	for _, tc := range []struct {
		name, instructions string
		differs            []string
	}{
		{"the same", instructionsSHA256, []string{}},
		{"another version's", hashOf("other instructions"), []string{"judge.instructions_sha256"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			other := judgedWith(tc.instructions)
			for _, pair := range [][2]string{{other, current}, {current, other}} {
				report := mustDiff(t, pair[0], pair[1])
				if report.Identical != (len(tc.differs) == 0) || report.Accepted != (AcceptedDiff{Unchanged: 2}) {
					t.Errorf("report %+v", report)
				}
				if len(report.RecipeDiffers) != 0 || !reflect.DeepEqual(report.ProvenanceDiffers, tc.differs) {
					t.Errorf("recipe %v, provenance %v, want %v", report.RecipeDiffers, report.ProvenanceDiffers, tc.differs)
				}
				reportText(t, report)
			}
		})
	}
}

func TestDiffRefusals(t *testing.T) {
	const changed = " does not match its manifest: the dataset is incomplete or was changed after it was written"
	overwrite := func(t *testing.T, dir, name, text string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	remove := func(t *testing.T, dir, name string) {
		t.Helper()
		if err := os.Remove(filepath.Join(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	// These are whole datasets by their hashes, whose manifest and files contradict each other.
	crafted := func(m dataset.Manifest, keep []string, rejects ...dataset.Reject) func(*testing.T, *DiffOptions) {
		return func(t *testing.T, opt *DiffOptions) { opt.New = diffDataset(t, m, keep, rejects...) }
	}
	oneRejected := func(edit func(*dataset.Manifest)) dataset.Manifest {
		m := diffManifest("record", 3, dataset.NewFilterStat("schema", 3, 1))
		edit(&m)
		return m
	}
	asItIs := func(*dataset.Manifest) {}
	two := []string{title(0), title(2)}
	const wrongFilters = "new dataset: manifest.json: its filters member is not what rejects.jsonl gives"
	const wrongReject = " is not the one reject of a record of this dataset"
	const wrongRecord = " is not the accepted record that manifest.json and rejects.jsonl leave for it"

	for _, tc := range []struct {
		name    string
		prepare func(t *testing.T, opt *DiffOptions)
		want    string
	}{
		{"no data.jsonl", func(t *testing.T, opt *DiffOptions) { remove(t, opt.New, "data.jsonl") }, "new dataset: the dataset is incomplete: run its recipe again to finish it"},
		{"no rejects.jsonl in the old one", func(t *testing.T, opt *DiffOptions) { remove(t, opt.Old, "rejects.jsonl") }, "old dataset: the dataset is incomplete: run its recipe again to finish it"},
		{"no manifest.json", func(t *testing.T, opt *DiffOptions) { remove(t, opt.New, "manifest.json") }, "new dataset: there is no manifest.json: not a dataset directory"},
		{"a changed data.jsonl", func(t *testing.T, opt *DiffOptions) { overwrite(t, opt.New, "data.jsonl", title(0)+"\n") }, "new dataset: data.jsonl" + changed},
		{"a changed rejects.jsonl in the old one", func(t *testing.T, opt *DiffOptions) { overwrite(t, opt.Old, "rejects.jsonl", "") }, "old dataset: rejects.jsonl" + changed},
		{"another tool's manifest", func(t *testing.T, opt *DiffOptions) {
			overwrite(t, opt.New, "manifest.json", `{"name":"`+marker+`"}`)
		}, "new dataset: manifest.json is not a datagen manifest"},
		{"a manifest with other spacing", func(t *testing.T, opt *DiffOptions) {
			overwrite(t, opt.New, "manifest.json", files(t, opt.New)[2]+"\n")
		}, "new dataset: manifest.json is not, byte for byte, as this tool writes it: it was changed after it was written"},
		{"a judged dataset from before the instructions were recorded", func(t *testing.T, opt *DiffOptions) {
			m := diffManifest("qa", 1, dataset.NewFilterStat("schema", 1, 0), dataset.NewFilterStat("judge", 1, 0))
			m.Judge = diffJudge(hashOf("synthetic input"), instructionsSHA256)
			opt.New = diffDataset(t, m, []string{qaRecordLine(0)})
			overwrite(t, opt.New, "manifest.json", swapIn(t, files(t, opt.New)[2], "    \"instructions_sha256\": \""+instructionsSHA256+"\",\n", ""))
		}, "new dataset: the judge's instructions are not recorded, as in earlier versions of datagen: judge the input again into a new directory"},

		{"fewer records than counted", crafted(oneRejected(asItIs), two[:1], schemaReject(1)), "new dataset: data.jsonl has 1 records, its manifest counts 2 accepted"},
		{"more records than counted", crafted(oneRejected(asItIs), append([]string{title(9)}, two...), schemaReject(1)), "new dataset: data.jsonl line 3" + wrongRecord},
		{"a record that is not JSON", crafted(oneRejected(asItIs), []string{title(0), marker}, schemaReject(1)), "new dataset: data.jsonl line 2" + wrongRecord},
		{"fewer rejects than counted", crafted(oneRejected(asItIs), two), "new dataset: rejects.jsonl has 0 records, its manifest counts 1 rejected"},
		{"a reject of no record", crafted(oneRejected(asItIs), two, schemaReject(3)), "new dataset: rejects.jsonl line 1" + wrongReject},
		{"a record rejected twice", crafted(oneRejected(asItIs), two, schemaReject(1), schemaReject(1)), "new dataset: rejects.jsonl line 2" + wrongReject},
		{"a filter with another count", crafted(oneRejected(func(m *dataset.Manifest) { m.Filters[0] = dataset.NewFilterStat("schema", 3, 0) }), two, schemaReject(1)), wrongFilters},
		{"a filter with another rate", crafted(oneRejected(func(m *dataset.Manifest) { m.Filters[0].AcceptanceRate = new(float64) }), two, schemaReject(1)), wrongFilters},
		{"a filter that is not listed", crafted(oneRejected(func(m *dataset.Manifest) { m.Filters = nil }), two, schemaReject(1)), wrongFilters},
		{"another kind", crafted(diffManifest("task", 0), nil), "the datasets are of different kinds, record and task: their records cannot be matched"},
		{"a qa record at another index", func(t *testing.T, opt *DiffOptions) {
			opt.Old = diffDataset(t, diffManifest("qa", 1), []string{qaRecordLine(0)})
			opt.New = diffDataset(t, diffManifest("qa", 1), []string{qaRecordLine(7)})
		}, "new dataset: data.jsonl line 1" + wrongRecord},
		{"a task given twice", func(t *testing.T, opt *DiffOptions) {
			opt.Old = diffDataset(t, diffManifest("task", 0), nil)
			opt.New = diffDataset(t, diffManifest("task", 2), []string{`{"id":"a"}`, `{"id":"a"}`})
		}, "new dataset: data.jsonl line 2" + wrongRecord},

		{"one directory", func(t *testing.T, opt *DiffOptions) { opt.New = filepath.Join(opt.Old, ".") }, "the old and the new dataset are the same directory"},
		{"a report in the old dataset", func(t *testing.T, opt *DiffOptions) { opt.Out = filepath.Join(opt.Old, "diff.json") }, "the report cannot go into a dataset directory"},
		{"a report in the new dataset", func(t *testing.T, opt *DiffOptions) { opt.Out = filepath.Join(opt.New, "diff.json") }, "the report cannot go into a dataset directory"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			outDir := t.TempDir()
			opt := DiffOptions{Old: twoRecords(t), New: twoRecords(t), Out: filepath.Join(outDir, "diff.json")}
			tc.prepare(t, &opt)
			before := [2][]string{entries(t, opt.Old), entries(t, opt.New)}
			report, err := Diff(t.Context(), opt)
			if err == nil || err.Error() != tc.want {
				t.Fatalf("err = %v, want %q", err, tc.want)
			}
			quiet(t, "the error", err.Error())
			if !reflect.DeepEqual(report, DiffReport{}) {
				t.Errorf("a report beside the error: %+v", report)
			}
			if got := entries(t, outDir); len(got) != 0 {
				t.Errorf("the failed diff left %v", got)
			}
			if after := [2][]string{entries(t, opt.Old), entries(t, opt.New)}; !reflect.DeepEqual(after, before) {
				t.Errorf("the dataset directories hold %v, held %v", after, before)
			}
		})
	}
}

func TestDiffCanceledEmptyDatasets(t *testing.T) {
	older := diffDataset(t, diffManifest("record", 0), nil)
	newer := diffDataset(t, diffManifest("record", 0), nil)
	// Verify the fixture is accepted normally before checking cancellation.
	if report, err := Diff(t.Context(), DiffOptions{Old: older, New: newer}); err != nil || !report.Identical {
		t.Fatalf("valid empty datasets: report = %+v, err = %v", report, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := Diff(ctx, DiffOptions{Old: older, New: newer}); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled empty diff: err = %v, want context.Canceled", err)
	}
}

func TestDiffReportFileIsWrittenOnce(t *testing.T) {
	older, newer, outDir := twoRecords(t), twoRecords(t), t.TempDir()
	out := filepath.Join(outDir, "diff.json")

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := Diff(ctx, DiffOptions{Old: older, New: newer, Out: out}); !errors.Is(err, context.Canceled) {
		t.Errorf("a cancelled diff: err = %v", err)
	}
	if got := entries(t, outDir); len(got) != 0 {
		t.Errorf("a cancelled diff left %v", got)
	}

	report, err := Diff(t.Context(), DiffOptions{Old: older, New: newer, Out: out})
	if err != nil {
		t.Fatal(err)
	}
	if got := string(mustRead(t, out)); got != reportText(t, report) {
		t.Errorf("the file holds %q", got)
	}
	if got := entries(t, outDir); !reflect.DeepEqual(got, []string{"diff.json"}) {
		t.Errorf("the output folder holds %v", got)
	}

	// What is at the name is left as it is, whatever it holds.
	if err := os.WriteFile(out, []byte("kept\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Diff(t.Context(), DiffOptions{Old: older, New: newer, Out: out}); err == nil || err.Error() != "output "+out+": exists; it is left as it is" {
		t.Errorf("an existing report: err = %v", err)
	}
	if got := string(mustRead(t, out)); got != "kept\n" {
		t.Errorf("the existing report is now %q", got)
	}
}

func TestDifferingMembers(t *testing.T) {
	members := func(text string) map[string]any {
		got, err := manifestMembers([]byte(text))
		if err != nil {
			t.Fatal(err)
		}
		return got
	}
	// Two seeds that are one float64, a member of an object, and objects only one side has.
	got := differing("", members(`{"seed":9007199254740992,"model":{"id":"a","family":"f"},"judge":{"x":1},"same":1}`),
		members(`{"seed":9007199254740993,"model":{"id":"b","family":"f"},"bridge":{"y":1},"same":1}`))
	if want := []string{"bridge", "judge", "model.id", "seed"}; !reflect.DeepEqual(got, want) {
		t.Errorf("differing = %v, want %v", got, want)
	}
}

func TestDiffRejectsNestedOutput(t *testing.T) {
	older, newer := twoRecords(t), twoRecords(t)
	for _, dir := range []string{older, newer} {
		nested := filepath.Join(dir, "nested", "deeper")
		if err := os.MkdirAll(nested, 0o755); err != nil {
			t.Fatal(err)
		}
		out := filepath.Join(nested, "diff.json")
		_, err := Diff(t.Context(), DiffOptions{Old: older, New: newer, Out: out})
		if err == nil || err.Error() != "the report cannot go into a dataset directory" {
			t.Fatalf("nested output: %v", err)
		}
		if _, err := os.Stat(out); !os.IsNotExist(err) {
			t.Fatalf("unexpected output: %v", err)
		}
	}
}

func TestDiffRejectsRepeatedZeroRejectFilter(t *testing.T) {
	older := twoRecords(t)
	m := diffManifest("record", 1, dataset.NewFilterStat("schema", 1, 0), dataset.NewFilterStat("schema", 1, 0))
	newer := diffDataset(t, m, []string{title(0)})
	if _, err := Diff(t.Context(), DiffOptions{Old: older, New: newer}); !errors.Is(err, errFiltersDiffer) {
		t.Fatalf("expected duplicate filter refusal, got %v", err)
	}
}

func TestDiffFilterReachability(t *testing.T) {
	older := twoRecords(t)
	reject := dataset.Reject{Index: 1, Filter: "complete", Reason: marker, Raw: marker}
	for _, tc := range []struct {
		name    string
		checked int
		valid   bool
	}{
		{"schema", 3, false}, {"schema", 1, false}, {"schema", 2, true},
		{"grounded", 3, false}, {"grounded", 1, true},
		{"scenario", 1, false}, {"duplicate", 1, false}, {"judge", 1, false},
	} {
		t.Run(tc.name+strconv.Itoa(tc.checked), func(t *testing.T) {
			m := diffManifest("record", 3, dataset.NewFilterStat("complete", 3, 1), dataset.NewFilterStat(tc.name, tc.checked, 0))
			newer := diffDataset(t, m, []string{title(0), title(2)}, reject)
			_, err := Diff(t.Context(), DiffOptions{Old: older, New: newer})
			if tc.valid && err != nil || !tc.valid && !errors.Is(err, errFiltersDiffer) {
				t.Fatalf("valid=%t, err=%v", tc.valid, err)
			}
		})
	}
}

func TestDiffIdentityMustBeExactAndUnique(t *testing.T) {
	for _, tc := range []struct{ kind, line string }{
		{"task", "{\"id\":\"a\",\"id\":\"a\"}"},
		{"task", "{\"ID\":\"a\"}"},
		{"task", "{\"id\":\"a\",\"ID\":\"b\"}"},
		{"qa", "{\"index\":0,\"index\":0,\"question\":\"q\"}"},
		{"qa", "{\"Index\":0,\"question\":\"q\"}"},
		{"qa", "{\"index\":0,\"Index\":0,\"question\":\"q\"}"},
	} {
		t.Run(tc.kind+tc.line, func(t *testing.T) {
			older := diffDataset(t, diffManifest(tc.kind, 0), nil)
			newer := diffDataset(t, diffManifest(tc.kind, 1), []string{tc.line})
			if _, err := Diff(t.Context(), DiffOptions{Old: older, New: newer}); err == nil || !strings.Contains(err.Error(), "not the accepted record") {
				t.Fatalf("err = %v", err)
			}
		})
	}
}

func TestRecordKeyOfATaskIsAValidID(t *testing.T) {
	longest := strings.Repeat("a", 64)
	for _, tc := range []struct {
		name, id string // the id as it stands in the line, a JSON value
		key      string // empty when it is refused
	}{
		{"one letter", `"a"`, "a"},
		{"every sort of character", `"Az09_-"`, "Az09_-"},
		{"64 characters", `"` + longest + `"`, longest},
		{"escaped ASCII", `"\u0061\u002d\u005F1"`, "a-_1"},
		{"64 characters, one escaped", `"\u0061` + longest[1:] + `"`, longest},

		{"65 characters", `"` + longest + `a"`, ""},
		{"empty", `""`, ""},
		{"a space", `" "`, ""},
		{"a space before", `" a"`, ""},
		{"a space after", `"a "`, ""},
		{"a newline after", `"a\n"`, ""},
		{"a tab inside", `"a\tb"`, ""},
		{"a NUL", `"a\u0000"`, ""},
		{"other punctuation", `"a.b"`, ""},
		{"raw invalid UTF-8", "\"a\xff\"", ""},
		{"a cut-off UTF-8 sequence", "\"a\xc3\"", ""},
		{"a surrogate in raw UTF-8", "\"a\xed\xa0\x80\"", ""},
		{"a lone high surrogate", `"a\ud800"`, ""},
		{"a lone low surrogate", `"a\udc00"`, ""},
		{"surrogates in the wrong order", `"\udc00\ud800"`, ""},
		{"a surrogate pair", `"\ud83d\ude00"`, ""},
		{"a real U+FFFD", `"\ufffd"`, ""},
		{"an accented letter", `"caf\u00e9"`, ""},
		{"a raw accented letter", "\"caf\u00e9\"", ""},
		{"digits of another script", `"\u0661"`, ""},
		{"null", `null`, ""},
		{"a number", `1`, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			key, ok := recordKey("task", 0, []byte(`{"id":`+tc.id+`,"prompt":"p","gate":["g"]}`))
			if ok != (tc.key != "") || ok && key != tc.key {
				t.Errorf("recordKey = %q, %t, want %q", key, ok, tc.key)
			}
		})
	}
}

func TestDiffOutputAlias(t *testing.T) {
	older, newer := twoRecords(t), twoRecords(t)
	nested := filepath.Join(older, "nested")
	if err := os.Mkdir(nested, 0755); err != nil {
		t.Fatal(err)
	}
	alias := filepath.Join(t.TempDir(), "alias")
	if err := os.Symlink(nested, alias); err != nil {
		t.Skipf("directory symlinks unavailable: %v", err)
	}
	_, err := Diff(t.Context(), DiffOptions{Old: older, New: newer, Out: filepath.Join(alias, "report.json")})
	if err == nil || err.Error() != "the report cannot go into a dataset directory" {
		t.Fatalf("err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(nested, "report.json")); !os.IsNotExist(err) {
		t.Fatalf("unexpected report: %v", err)
	}
}

func TestDiffNamesTheResultsThatDiffer(t *testing.T) {
	older := twoRecords(t)
	m := diffManifest("record", 3, dataset.NewFilterStat("schema", 3, 1))
	other := schemaReject(1)
	other.Raw += " again"
	moreRejects := diffManifest("record", 3, dataset.NewFilterStat("schema", 3, 2))
	for _, tc := range []struct {
		name  string
		newer string
		want  []string
	}{
		{"another rejected reply", diffDataset(t, m, []string{title(0), title(2)}, other), []string{"files.rejects.jsonl.sha256"}},
		{"another number of rejects", diffDataset(t, moreRejects, []string{title(0)}, schemaReject(1), schemaReject(2)),
			[]string{"counts.accepted", "counts.rejected", "files.data.jsonl.sha256", "files.rejects.jsonl.sha256", "filters"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			report := mustDiff(t, older, tc.newer)
			if report.Identical || !reflect.DeepEqual(report.ResultsDiffer, tc.want) || len(report.RecipeDiffers)+len(report.ProvenanceDiffers) != 0 {
				t.Errorf("report %+v, want results %v", report, tc.want)
			}
		})
	}
}

func TestGroundingCountFollowsFromTheRecords(t *testing.T) {
	s := newQASpace(t)
	answerable, unanswerable := s.kinds()
	// One record with a quote for each way out, and a duplicate that has none.
	s.sc.setGenerate(func(index int, a asked) (string, string) {
		switch index {
		case answerable[1]:
			return qaReply(questionOf(index), answerOf(index), "not in the document"), "stop"
		case answerable[2]:
			return qaReply(questionOf(answerable[0]), answerOf(index), quoteOf(mentioned(a.User)[0].Text)), "stop"
		case unanswerable[1]:
			return `{"question":"` + questionOf(unanswerable[0]) + `"}`, "stop"
		}
		return "", ""
	})
	s.sc.setJudge(func(index int, _ string, _ asked) (string, string) {
		if index == answerable[3] {
			return `{"reason":"r","supported":false}`, "stop"
		}
		return "", ""
	})
	if got := s.mustRun(4); got.Rejected != 3 {
		t.Fatalf("the run: %+v, want 3 rejected", got)
	}
	if got := s.mustJudge(); got.Rejected != 1 {
		t.Fatalf("the judge pass: %+v, want 1 rejected", got)
	}
	rec := s.load()
	for name, dir := range map[string]string{"generated": s.out, "judged": s.judged} {
		t.Run(name, func(t *testing.T) {
			older := t.TempDir()
			if err := os.CopyFS(older, os.DirFS(dir)); err != nil {
				t.Fatal(err)
			}
			manifest := filepath.Join(dir, "manifest.json")
			var m dataset.Manifest
			if err := json.Unmarshal(mustRead(t, manifest), &m); err != nil {
				t.Fatal(err)
			}
			if m.Filters[2].Name != "grounded" || m.Filters[2].Checked != len(answerable) {
				t.Fatalf("the manifest lists %+v, want grounded with %d checked", m.Filters[2], len(answerable))
			}
			for checked := 1; checked <= m.Counts.Records; checked++ {
				m.Filters[2] = dataset.NewFilterStat("grounded", checked, 1)
				text, err := m.Text()
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(manifest, text, 0o644); err != nil {
					t.Fatal(err)
				}
				_, err = Diff(t.Context(), DiffOptions{Old: older, New: dir})
				if valid := checked == len(answerable); valid && err != nil || !valid && !errors.Is(err, errFiltersDiffer) {
					t.Errorf("diff with %d checked: err = %v", checked, err)
				}
				if name == "judged" {
					continue
				}
				_, err = preflightPrevious(t.Context(), dir, rec)
				if valid := checked == len(answerable); valid && err != nil || !valid && !errors.Is(err, errFiltersDiffer) {
					t.Errorf("nightly with %d checked: err = %v", checked, err)
				}
			}
		})
	}
}

func TestRejectOfAQuoteFilterNeedsAQARecord(t *testing.T) {
	older := diffDataset(t, diffManifest("qa", 0), nil)
	for _, name := range []string{"duplicate", "judge"} {
		m := diffManifest("qa", 1, dataset.NewFilterStat(name, 1, 1))
		newer := diffDataset(t, m, nil, dataset.Reject{Index: 0, Filter: name, Reason: marker, Raw: marker})
		_, err := Diff(t.Context(), DiffOptions{Old: older, New: newer})
		if want := "new dataset: rejects.jsonl line 1 has no qa record that its filter can have rejected"; err == nil || err.Error() != want {
			t.Errorf("%s: err = %v, want %q", name, err, want)
		}
	}
}

func TestGroundingCountOfUnanswerableRecords(t *testing.T) {
	const plain = `{"index":0,"answerable":false,"question":"q"}`
	const conversation = `{"index":0,"answerable":false,"history":[{"question":"a","answer":"b","quote":"c"}],"question":"q"}`
	for _, tc := range []struct {
		name, line string
		checked    int
		valid      bool
	}{
		{"no quote", plain, 0, true}, {"no quote, yet checked", plain, 1, false},
		{"a history", conversation, 1, true}, {"a history, not checked", conversation, 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := diffDataset(t, diffManifest("qa", 1, dataset.NewFilterStat("grounded", tc.checked, 0)), []string{tc.line})
			_, err := Diff(t.Context(), DiffOptions{Old: diffDataset(t, diffManifest("qa", 0), nil), New: dir})
			if tc.valid && err != nil || !tc.valid && !errors.Is(err, errFiltersDiffer) {
				t.Errorf("err = %v", err)
			}
		})
	}
	unstated := diffDataset(t, diffManifest("qa", 1), []string{`{"index":0,"question":"q"}`})
	if _, err := Diff(t.Context(), DiffOptions{Old: diffDataset(t, diffManifest("qa", 0), nil), New: unstated}); err == nil {
		t.Error("a qa record that does not say whether it has an answer was accepted")
	}
}

// editAt makes one change when the context is asked for the nth time.
type editAt struct {
	context.Context
	left int
	edit func()
}

func (c *editAt) Err() error {
	if c.left--; c.left == 0 {
		c.edit()
	}
	return nil
}

func TestManifestChangedWhileItIsReadIsRefused(t *testing.T) {
	rec := &recipe.Recipe{Name: "synthetic", Kind: "record", Seed: 100}
	chain := func() string {
		return diffDataset(t, diffManifest("record", 2, filterStatsOver(2, nightlyChains["record"]...)...), []string{title(0), title(1)})
	}
	for name, read := range map[string]func(ctx context.Context, changed, other string) error{
		"the old one": func(ctx context.Context, changed, other string) error {
			_, err := Diff(ctx, DiffOptions{Old: changed, New: other})
			return err
		},
		"the new one": func(ctx context.Context, changed, other string) error {
			_, err := Diff(ctx, DiffOptions{Old: other, New: changed})
			return err
		},
		"before a night": func(ctx context.Context, changed, _ string) error {
			_, err := preflightPrevious(ctx, changed, rec)
			return err
		},
	} {
		t.Run(name, func(t *testing.T) {
			other, edits := chain(), 0
			// At whatever point the change comes, the reading ends in an error.
			for n := 1; ; n++ {
				changed := chain()
				manifest := filepath.Join(changed, "manifest.json")
				ctx := &editAt{Context: t.Context(), left: n, edit: func() {
					edits++
					if err := os.WriteFile(manifest, append(mustRead(t, manifest), '\n'), 0o644); err != nil {
						t.Error(err)
					}
				}}
				err := read(ctx, changed, other)
				if ctx.left > 0 {
					if err != nil {
						t.Errorf("unchanged: %v", err)
					}
					break
				}
				if err == nil {
					t.Errorf("a change at look %d went unnoticed", n)
				}
			}
			if edits < 4 {
				t.Errorf("only %d points were tried", edits)
			}
		})
	}
}

// linkedFolder returns a path through a link and its parent, the folder it leads to and the other one, and what these two hold: on Windows, which cleans a path before it follows a link, the folder of the link, elsewhere the parent of the link's target.
func linkedFolder(t *testing.T) (given, reached, other string, held [2][]string) {
	t.Helper()
	storage, beside := t.TempDir(), t.TempDir()
	if err := os.Mkdir(filepath.Join(storage, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(storage, "sub"), filepath.Join(beside, "link")); err != nil {
		// An ordinary Windows account may not make links; CI's may.
		if runtime.GOOS == "windows" && os.Getenv("CI") == "" {
			t.Skipf("directory symlinks unavailable: %v", err)
		}
		t.Fatal(err)
	}
	given = beside + "/link/.."
	if runtime.GOOS == "windows" {
		return given, beside, storage, [2][]string{{"link"}, {"sub"}}
	}
	return given, storage, beside, [2][]string{{"sub"}, {"link"}}
}

func TestReportGoesWhereTheSystemTakesItsPath(t *testing.T) {
	given, reached, other, held := linkedFolder(t)
	if _, err := Diff(t.Context(), DiffOptions{Old: twoRecords(t), New: twoRecords(t), Out: given + "/report.json"}); err != nil {
		t.Fatal(err)
	}
	want := append([]string{"report.json"}, held[0]...)
	slices.Sort(want)
	if got := entries(t, reached); !reflect.DeepEqual(got, want) {
		t.Errorf("the folder the path leads to holds %v, want %v", got, want)
	}
	if got := entries(t, other); !reflect.DeepEqual(got, held[1]) {
		t.Errorf("the other folder holds %v, want %v", got, held[1])
	}

	// The same way into a dataset directory, which only the link leads to.
	if runtime.GOOS == "windows" {
		return
	}
	older := twoRecords(t)
	if err := os.Mkdir(filepath.Join(older, "nested"), 0o755); err != nil {
		t.Fatal(err)
	}
	into := filepath.Join(t.TempDir(), "link")
	if err := os.Symlink(filepath.Join(older, "nested"), into); err != nil {
		t.Fatal(err)
	}
	if _, err := Diff(t.Context(), DiffOptions{Old: older, New: twoRecords(t), Out: into + "/../report.json"}); err == nil || err.Error() != "the report cannot go into a dataset directory" {
		t.Errorf("err = %v", err)
	}
}

func TestDiffKnowsADirectoryByAnotherSpelling(t *testing.T) {
	older, newer := twoRecords(t), twoRecords(t)
	other := filepath.Join(filepath.Dir(older), strings.ToUpper(filepath.Base(older)))
	if _, err := os.Stat(other); err != nil {
		t.Skip("this file system tells upper and lower case apart")
	}
	if _, err := Diff(t.Context(), DiffOptions{Old: older, New: other}); err == nil || err.Error() != "the old and the new dataset are the same directory" {
		t.Errorf("one directory in two spellings: %v", err)
	}
	if _, err := Diff(t.Context(), DiffOptions{Old: older, New: newer, Out: filepath.Join(other, "report.json")}); err == nil || err.Error() != "the report cannot go into a dataset directory" {
		t.Errorf("a report into a dataset in another spelling: %v", err)
	}
	folder := t.TempDir()
	if err := os.WriteFile(filepath.Join(folder, "report.json"), []byte("kept"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Diff(t.Context(), DiffOptions{Old: older, New: newer, Out: filepath.Join(folder, "REPORT.json")}); err == nil {
		t.Error("an existing report in another spelling was accepted")
	}
	if got := string(mustRead(t, filepath.Join(folder, "report.json"))); got != "kept" {
		t.Errorf("the existing report is now %q", got)
	}
}

func TestDiffReadsADatasetFromBeforeTheUnfinishedAnswerCheck(t *testing.T) {
	s := newQASpace(t)
	answerable, _ := s.kinds()
	generatedForJudge(t, s)
	older := t.TempDir()
	if err := os.CopyFS(older, os.DirFS(s.out)); err != nil {
		t.Fatal(err)
	}
	s.rewrite("data.jsonl", func(text string) string {
		return swapIn(t, text, `"answer":"`+answerOf(answerable[0])+`"`, `"answer":"Run the following command:"`)
	})
	if report := mustDiff(t, s.out, older); report.Accepted != (AcceptedDiff{Changed: 1, Unchanged: 10}) {
		t.Errorf("accepted %+v", report.Accepted)
	}
}
