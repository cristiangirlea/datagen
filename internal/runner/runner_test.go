package runner

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/cristiangirlea/datagen/internal/cache"
	"github.com/cristiangirlea/datagen/internal/dataset"
	"github.com/cristiangirlea/datagen/internal/model"
	"github.com/cristiangirlea/datagen/internal/recipe"
)

const schemaText = `{"type":"object","properties":{"title":{"type":"string","minLength":3},"salary":{"type":"integer","minimum":0}},"required":["title","salary"],"additionalProperties":false}`

// recipeText wraps the members a test is about in the ones every test shares.
func recipeText(endpoint, members string) string {
	return `{
  "kind": "record",
  "name": "postings",
  "endpoint": "` + endpoint + `/v1",
  "model": {"id": "gpt-oss-20b", "file_sha256": "00000000000000000000000000000000000000000000000000000000000000AA"},
  "sampling": {"temperature": 0.8, "top_p": 0.95, "max_tokens": 64},
  ` + members + `,
  "schema": ` + schemaText + `
}`
}

type call struct {
	N      int // arrival number, from 1
	Seed   int64
	Method string
	Path   string
	Header http.Header
	Body   []byte
	Gone   <-chan struct{} // closed when the client hangs up
}

// fake is the model server: it records every request and tracks how many are in flight.
type fake struct {
	*httptest.Server
	mu       sync.Mutex
	calls    []call
	inFlight int
	peak     int
}

func newFake(t *testing.T, answer func(c call) (status int, body string)) *fake {
	t.Helper()
	f := &fake{}
	f.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var parsed struct {
			Seed int64 `json:"seed"`
		}
		json.Unmarshal(body, &parsed)
		f.mu.Lock()
		c := call{N: len(f.calls) + 1, Seed: parsed.Seed, Method: r.Method, Path: r.URL.Path, Header: r.Header.Clone(), Body: body, Gone: r.Context().Done()}
		f.calls = append(f.calls, c)
		f.inFlight++
		f.peak = max(f.peak, f.inFlight)
		f.mu.Unlock()
		status, reply := answer(c)
		f.mu.Lock()
		f.inFlight--
		f.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		io.WriteString(w, reply)
	}))
	t.Cleanup(f.Close)
	return f
}

func (f *fake) count() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

func (f *fake) seen() []call {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]call(nil), f.calls...)
}

func (f *fake) peakInFlight() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.peak
}

func completion(content, finishReason string) string {
	type message struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}
	type choice struct {
		Index        int     `json:"index"`
		Message      message `json:"message"`
		FinishReason string  `json:"finish_reason"`
	}
	data, _ := json.Marshal(map[string]any{
		"object":  "chat.completion",
		"choices": []choice{{Message: message{Role: "assistant", Content: content}, FinishReason: finishReason}},
	})
	return string(data)
}

func record(seed int64) string {
	return fmt.Sprintf(`{"title":"Job %d","salary":%d}`, seed, seed)
}

func good(c call) (int, string) {
	return 200, completion(record(c.Seed), "stop")
}

// space is one run's files: a recipe, an output directory and a cache.
type space struct {
	t      *testing.T
	recipe string
	out    string
	cache  string
}

func newSpace(t *testing.T) *space {
	t.Helper()
	dir := t.TempDir()
	return &space{t: t, recipe: filepath.Join(dir, "recipe.json"), out: filepath.Join(dir, "out"), cache: filepath.Join(dir, "cache")}
}

func (s *space) write(text string) {
	s.t.Helper()
	if err := os.MkdirAll(filepath.Dir(s.recipe), 0o755); err != nil {
		s.t.Fatal(err)
	}
	if err := os.WriteFile(s.recipe, []byte(text), 0o644); err != nil {
		s.t.Fatal(err)
	}
}

func fastClient() *model.Client {
	c := model.NewClient()
	c.Backoff = time.Millisecond
	return c
}

func (s *space) run(parallel int) (Summary, error) {
	return s.runWith(context.Background(), parallel, fastClient())
}

func (s *space) runWith(ctx context.Context, parallel int, client *model.Client) (Summary, error) {
	return Run(ctx, Options{Recipe: s.recipe, Out: s.out, Cache: s.cache, Parallel: parallel, Client: client})
}

func (s *space) mustRun(parallel int) Summary {
	s.t.Helper()
	summary, err := s.run(parallel)
	if err != nil {
		s.t.Fatalf("Run: %v", err)
	}
	return summary
}

// dir is the output directory as Run holds it from before the first call, closed when the test ends.
func (s *space) dir(rec *recipe.Recipe) *dataset.Dir {
	s.t.Helper()
	d, err := dataset.Open(s.out, rec.Hash)
	if err != nil {
		s.t.Fatal(err)
	}
	s.t.Cleanup(func() { d.Close() })
	return d
}

func (s *space) file(name string) string {
	s.t.Helper()
	data, err := os.ReadFile(filepath.Join(s.out, name))
	if err != nil {
		s.t.Fatal(err)
	}
	return string(data)
}

func (s *space) dataset() [3]string {
	s.t.Helper()
	return [3]string{s.file("data.jsonl"), s.file("rejects.jsonl"), s.file("manifest.json")}
}

func (s *space) outNames() []string {
	s.t.Helper()
	entries, err := os.ReadDir(s.out)
	if err != nil {
		s.t.Fatal(err)
	}
	names := []string{}
	for _, e := range entries {
		names = append(names, e.Name())
	}
	sort.Strings(names)
	return names
}

// entries lists the cache's entry files.
func (s *space) entries() []string {
	s.t.Helper()
	files, err := filepath.Glob(filepath.Join(s.cache, "*", "*"))
	if err != nil {
		s.t.Fatal(err)
	}
	return files
}

const mixedMembers = `"seed": 100,
  "prompt": "Write a job posting for a {{role}}.",
  "inputs": [{"role": "welder"}, {"role": "baker"}, {"role": "fitter"}, {"role": "joiner"}],
  "per_input": 2`

// mixed gives three records to keep and five to reject, two by the first filter and three by the second.
func mixed(c call) (int, string) {
	switch c.Seed {
	case 100:
		return 200, completion("{ \"title\": \"Welder\",\n  \"salary\": 30000 }", "stop")
	case 101:
		return 200, completion(`{"title":"Wel`, "length")
	case 102:
		return 200, completion("", "stop")
	case 103:
		return 200, completion("Sure, here is a posting.", "stop")
	case 104:
		return 200, completion(`{"title":"Baker","salary":-5}`, "stop")
	case 105:
		return 200, completion(`{"salary":2.5e4,"title":"Baker"}`, "stop")
	case 106:
		return 200, completion(`{"title":"Fitter"}`, "stop")
	case 107:
		return 200, completion(`{"title":"Fitter","salary":41000}`, "stop")
	}
	return 400, "a seed the recipe does not ask for"
}

const mixedData = `{"title":"Welder","salary":30000}
{"salary":2.5e4,"title":"Baker"}
{"title":"Fitter","salary":41000}
`

const mixedRejects = `{"index":1,"filter":"complete","reason":"finish_reason is \"length\", not \"stop\"","raw":"{\"title\":\"Wel"}
{"index":2,"filter":"complete","reason":"content is empty","raw":""}
{"index":3,"filter":"schema","reason":"content is not a single JSON value","raw":"Sure, here is a posting."}
{"index":4,"filter":"schema","reason":"$.salary: minimum 0: got -5","raw":"{\"title\":\"Baker\",\"salary\":-5}"}
{"index":6,"filter":"schema","reason":"$: required: property \"salary\" is missing","raw":"{\"title\":\"Fitter\"}"}
`

const mixedManifest = `{
  "recipe": {
    "sha256": "RECIPE-SHA256",
    "name": "postings",
    "kind": "record"
  },
  "endpoint": "SERVER/v1",
  "model": {
    "id": "gpt-oss-20b",
    "file_sha256": "00000000000000000000000000000000000000000000000000000000000000aa"
  },
  "sampling": {
    "temperature": 0.8,
    "top_p": 0.95,
    "max_tokens": 64
  },
  "seed": 100,
  "counts": {
    "records": 8,
    "accepted": 3,
    "rejected": 5
  },
  "filters": [
    {
      "name": "complete",
      "checked": 8,
      "rejected": 2,
      "acceptance_rate": 0.75
    },
    {
      "name": "schema",
      "checked": 6,
      "rejected": 3,
      "acceptance_rate": 0.5
    }
  ],
  "files": {
    "data.jsonl": {
      "sha256": "0e262f92dc9f2b486b4523e83d648f266ee2800f55ae2e2cde71c1a5c80b45ef"
    },
    "rejects.jsonl": {
      "sha256": "5301dc02b966e79ba4f3ead729206e44a6ce7d4d6026d06323db799827627d70"
    }
  }
}
`

// complete fails the test unless the manifest's hashes are those of the two files beside it.
func (s *space) complete() {
	s.t.Helper()
	var manifest struct {
		Files map[string]struct {
			SHA256 string `json:"sha256"`
		} `json:"files"`
	}
	if err := json.Unmarshal([]byte(s.file("manifest.json")), &manifest); err != nil {
		s.t.Fatalf("manifest.json: %v", err)
	}
	if len(manifest.Files) != 2 {
		s.t.Errorf("the manifest names %d files, want 2", len(manifest.Files))
	}
	for _, name := range []string{"data.jsonl", "rejects.jsonl"} {
		sum := sha256.Sum256([]byte(s.file(name)))
		if got, want := manifest.Files[name].SHA256, hex.EncodeToString(sum[:]); got != want {
			s.t.Errorf("the manifest says %s has SHA-256 %q, the file has %s", name, got, want)
		}
	}
}

func TestDatasetDirectory(t *testing.T) {
	f := newFake(t, mixed)
	s := newSpace(t)
	text := recipeText(f.URL, mixedMembers)
	s.write(text)
	summary := s.mustRun(4)
	if want := (Summary{Records: 8, Accepted: 3, Rejected: 5, Calls: 8, CacheHits: 0}); summary != want {
		t.Errorf("summary %+v, want %+v", summary, want)
	}
	if got := s.file("data.jsonl"); got != mixedData {
		t.Errorf("data.jsonl:\n got %q\nwant %q", got, mixedData)
	}
	if got := s.file("rejects.jsonl"); got != mixedRejects {
		t.Errorf("rejects.jsonl:\n got %q\nwant %q", got, mixedRejects)
	}
	sum := sha256.Sum256([]byte(text))
	wantManifest := strings.NewReplacer("RECIPE-SHA256", hex.EncodeToString(sum[:]), "SERVER", f.URL).Replace(mixedManifest)
	// The two file hashes in mixedManifest are those of mixedData and mixedRejects, computed with sha256sum.
	if got := s.file("manifest.json"); got != wantManifest {
		t.Errorf("manifest.json:\n got %s\nwant %s", got, wantManifest)
	}
	s.complete()
	if got := s.outNames(); !reflect.DeepEqual(got, []string{"data.jsonl", "manifest.json", "rejects.jsonl"}) {
		t.Errorf("the output directory holds %v", got)
	}
}

func TestSecondRunMakesNoCallsAndWritesTheSameBytes(t *testing.T) {
	f := newFake(t, mixed)
	s := newSpace(t)
	s.write(recipeText(f.URL, mixedMembers))
	s.mustRun(4)
	first := s.dataset()
	if f.count() != 8 {
		t.Fatalf("the first run made %d requests, want 8", f.count())
	}
	written := s.identities()

	summary := s.mustRun(4)
	if f.count() != 8 {
		t.Errorf("the second run made %d requests, want 0", f.count()-8)
	}
	if want := (Summary{Records: 8, Accepted: 3, Rejected: 5, Calls: 0, CacheHits: 8}); summary != want {
		t.Errorf("second summary %+v, want %+v", summary, want)
	}
	if second := s.dataset(); second != first {
		t.Errorf("the second run changed the dataset:\n got %q\nwant %q", second, first)
	}
	// Not written again either: the three files are the ones the first run put there.
	if got := s.outNames(); !reflect.DeepEqual(got, datasetNames) {
		t.Errorf("the second run left %v in the output directory", got)
	}
	s.untouched(written)
	// Complete: the manifest's hashes are those of the two files, after the rerun as after the first run.
	s.complete()
	for _, want := range []string{
		`"sha256": "0e262f92dc9f2b486b4523e83d648f266ee2800f55ae2e2cde71c1a5c80b45ef"`,
		`"sha256": "5301dc02b966e79ba4f3ead729206e44a6ce7d4d6026d06323db799827627d70"`,
	} {
		if !strings.Contains(first[2], want) {
			t.Errorf("manifest.json lacks %s:\n%s", want, first[2])
		}
	}

	// A fresh directory and another level of concurrency: still the same bytes, from the cache alone.
	s.out = filepath.Join(filepath.Dir(s.out), "out again")
	s.mustRun(1)
	if f.count() != 8 {
		t.Errorf("the third run made %d requests, want 0", f.count()-8)
	}
	if third := s.dataset(); third != first {
		t.Errorf("a fresh output directory got another dataset:\n got %q\nwant %q", third, first)
	}
	if first[0] != mixedData || first[1] != mixedRejects {
		t.Errorf("the dataset itself is wrong: %q", first)
	}
}

func TestRestartOnlyAsksForWhatIsMissing(t *testing.T) {
	var healed atomic.Bool
	f := newFake(t, func(c call) (int, string) {
		if healed.Load() || c.N <= 3 {
			return good(c)
		}
		return 500, "out of memory"
	})
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 7`))

	_, err := s.run(1)
	if err == nil {
		t.Fatal("the run succeeded against a failing server")
	}
	if !strings.Contains(err.Error(), "record 3: ") || !strings.Contains(err.Error(), "HTTP 500") {
		t.Errorf("error %q, want it to name record 3 and the status", err)
	}
	if strings.Contains(err.Error(), "\n") {
		t.Errorf("the error spans lines: %q", err)
	}
	// Three answers, then record 3 tried once and retried three times.
	if f.count() != 7 {
		t.Errorf("the failed run made %d requests, want 7", f.count())
	}
	if got := len(s.entries()); got != 3 {
		t.Errorf("%d cache entries after the failed run, want 3", got)
	}
	if got := s.outNames(); len(got) != 0 {
		t.Errorf("the failed run left %v in the output directory", got)
	}

	healed.Store(true)
	before := f.count()
	summary := s.mustRun(1)
	if got := f.count() - before; got != 4 {
		t.Errorf("the restart made %d requests, want 4 (records 3 to 6)", got)
	}
	if want := (Summary{Records: 7, Accepted: 7, Rejected: 0, Calls: 4, CacheHits: 3}); summary != want {
		t.Errorf("summary %+v, want %+v", summary, want)
	}
	var seeds []int64
	for _, c := range f.seen()[before:] {
		seeds = append(seeds, c.Seed)
	}
	if !reflect.DeepEqual(seeds, []int64{3, 4, 5, 6}) {
		t.Errorf("the restart asked for seeds %v, want [3 4 5 6]", seeds)
	}
	want := `{"title":"Job 0","salary":0}
{"title":"Job 1","salary":1}
{"title":"Job 2","salary":2}
{"title":"Job 3","salary":3}
{"title":"Job 4","salary":4}
{"title":"Job 5","salary":5}
{"title":"Job 6","salary":6}
`
	if got := s.file("data.jsonl"); got != want {
		t.Errorf("data.jsonl:\n got %q\nwant %q", got, want)
	}
}

func decoded(t *testing.T, text string) any {
	t.Helper()
	var v any
	if err := json.Unmarshal([]byte(text), &v); err != nil {
		t.Fatalf("%v in %s", err, text)
	}
	return v
}

func TestRequestTheServerReceives(t *testing.T) {
	f := newFake(t, good)
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 42,
  "system": "You write {{style}} postings.",
  "prompt": "Write a job posting for a {{role}} in {{city}}.",
  "inputs": [{"role": "welder", "city": "Northbridge", "style": "short"}, {"role": "baker", "city": "Eastmere", "style": "long"}],
  "per_input": 2`))
	t.Setenv("OPENAI_API_KEY", "must-not-be-sent")
	s.mustRun(1)

	want := func(system, user string, seed int) string {
		return fmt.Sprintf(`{
  "model": "gpt-oss-20b",
  "messages": [{"role": "system", "content": %q}, {"role": "user", "content": %q}],
  "temperature": 0.8,
  "top_p": 0.95,
  "max_tokens": 64,
  "seed": %d,
  "response_format": {"type": "json_schema", "json_schema": {"name": "postings", "strict": true, "schema": %s}},
  "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}
}`, system, user, seed, schemaText)
	}
	wants := []string{
		want("You write short postings.", "Write a job posting for a welder in Northbridge.", 42),
		want("You write short postings.", "Write a job posting for a welder in Northbridge.", 43),
		want("You write long postings.", "Write a job posting for a baker in Eastmere.", 44),
		want("You write long postings.", "Write a job posting for a baker in Eastmere.", 45),
	}
	calls := f.seen()
	if len(calls) != len(wants) {
		t.Fatalf("%d requests, want %d", len(calls), len(wants))
	}
	for i, c := range calls {
		if c.Method != "POST" || c.Path != "/v1/chat/completions" {
			t.Errorf("request %d: %s %s, want POST /v1/chat/completions", i, c.Method, c.Path)
		}
		if got := c.Header.Get("Content-Type"); got != "application/json" {
			t.Errorf("request %d: Content-Type %q", i, got)
		}
		if len(c.Header.Values("Authorization")) != 0 {
			t.Errorf("request %d carries an Authorization header", i)
		}
		if !reflect.DeepEqual(decoded(t, string(c.Body)), decoded(t, wants[i])) {
			t.Errorf("request %d:\n got %s\nwant %s", i, c.Body, wants[i])
		}
	}
	if f.peakInFlight() != 1 {
		t.Errorf("%d requests in flight at once with --parallel 1", f.peakInFlight())
	}
}

func TestEveryContractInputCausesNewRequests(t *testing.T) {
	f := newFake(t, good)
	s := newSpace(t)
	base := recipeText(f.URL, `"seed": 7, "system": "Be brief.", "prompt": "Write a job posting."`)
	swap := func(old, replacement string) string {
		t.Helper()
		if strings.Count(base, old) != 1 {
			t.Fatalf("%q is not in the recipe exactly once", old)
		}
		return strings.Replace(base, old, replacement, 1)
	}
	// rerun runs the recipe twice, in a directory of its own, and returns the requests the first of the two runs made.
	out, recipes := s.out, 0
	rerun := func(text string) int {
		t.Helper()
		s.write(text)
		recipes++
		s.out = out + " " + strconv.Itoa(recipes)
		before := f.count()
		s.mustRun(1)
		made := f.count() - before
		if summary := s.mustRun(1); summary.Calls != 0 || summary.CacheHits != 1 || f.count() != before+made {
			t.Errorf("the rerun was not served from the cache: %+v", summary)
		}
		return made
	}
	if made := rerun(base); made != 1 {
		t.Fatalf("the base recipe made %d requests, want 1", made)
	}

	changes := []struct {
		name             string
		old, replacement string
	}{
		{"the endpoint", f.URL + "/v1", f.URL + "/other/v1"},
		{"the model file hash", `00000000000000000000000000000000000000000000000000000000000000AA`, `00000000000000000000000000000000000000000000000000000000000000AB`},
		{"the model id", `"id": "gpt-oss-20b"`, `"id": "gpt-oss-20b-q4"`},
		{"the user message", `Write a job posting.`, `Write a job advert.`},
		{"the system message", `Be brief.`, `Be thorough.`},
		{"a rule of the schema", `"minLength":3`, `"minLength":2`},
		{"the member order of the schema alone", `"required":["title","salary"],"additionalProperties":false`, `"additionalProperties":false,"required":["title","salary"]`},
		{"the temperature", `"temperature": 0.8`, `"temperature": 0.7`},
		{"top_p", `"top_p": 0.95`, `"top_p": 0.9`},
		{"max_tokens", `"max_tokens": 64`, `"max_tokens": 65`},
		{"the seed", `"seed": 7`, `"seed": 8`},
	}
	for _, change := range changes {
		// All share one cache: a request means no earlier recipe, the base included, had this key.
		if made := rerun(swap(change.old, change.replacement)); made != 1 {
			t.Errorf("changing %s made %d requests, want 1", change.name, made)
		}
	}
	if got, want := f.count(), 1+len(changes); got != want {
		t.Errorf("%d requests in total, want %d", got, want)
	}
	if last := f.seen()[1]; last.Path != "/other/v1/chat/completions" {
		t.Errorf("the changed endpoint was asked at %s", last.Path)
	}

	// Spacing in the recipe's schema changes the file, not the bytes that are sent.
	spaced := swap(`"type":"object","properties":{"title":{"type":"string","minLength":3}`, `"type" : "object",
      "properties": { "title": {"type": "string",   "minLength": 3}`)
	if made := rerun(spaced); made != 0 {
		t.Errorf("spacing in the schema made %d requests, want 0", made)
	}
}

func TestRecordsStayInOrderAndRequestsStayWithinParallel(t *testing.T) {
	const records, parallel = 8, 4
	var (
		mu       sync.Mutex
		arrived  int
		finished []int64
	)
	together := make(chan struct{})
	f := newFake(t, func(c call) (int, string) {
		mu.Lock()
		arrived++
		if arrived == parallel {
			close(together)
		}
		mu.Unlock()
		// The first four wait for each other: the server really holds four at once.
		select {
		case <-together:
		case <-time.After(10 * time.Second):
			return 400, "four requests were never in flight together"
		}
		// Later records answer sooner.
		time.Sleep(time.Duration(records-int(c.Seed)) * 20 * time.Millisecond)
		mu.Lock()
		finished = append(finished, c.Seed)
		mu.Unlock()
		return good(c)
	})
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 8`))
	summary := s.mustRun(parallel)
	if summary.Calls != records {
		t.Errorf("%d calls, want %d", summary.Calls, records)
	}
	if got := f.peakInFlight(); got != parallel {
		t.Errorf("at most %d requests were in flight, want exactly %d", got, parallel)
	}
	mu.Lock()
	order := append([]int64(nil), finished...)
	mu.Unlock()
	if reflect.DeepEqual(order, []int64{0, 1, 2, 3, 4, 5, 6, 7}) {
		t.Fatalf("the server answered in record order %v: the test did not shuffle anything", order)
	}
	want := `{"title":"Job 0","salary":0}
{"title":"Job 1","salary":1}
{"title":"Job 2","salary":2}
{"title":"Job 3","salary":3}
{"title":"Job 4","salary":4}
{"title":"Job 5","salary":5}
{"title":"Job 6","salary":6}
{"title":"Job 7","salary":7}
`
	if got := s.file("data.jsonl"); got != want {
		t.Errorf("data.jsonl (the server answered in order %v):\n got %q\nwant %q", order, got, want)
	}
}

func TestUnusableCacheEntryFailsTheRunUntilItIsRemoved(t *testing.T) {
	f := newFake(t, good)
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 5, "prompt": "Write a job posting.", "per_input": 2`))
	s.mustRun(1)
	first := s.dataset()
	entries := s.entries()
	if len(entries) != 2 {
		t.Fatalf("%d cache entries, want 2", len(entries))
	}
	for _, entry := range entries {
		name := filepath.Base(entry)
		if len(name) != 64+len(".json") || filepath.Base(filepath.Dir(entry)) != name[:2] {
			t.Errorf("entry %s is not <first two hex>/<sha256>.json", entry)
		}
	}
	// The entry's file is named after its key; each hash is that of "4:stop\n28:" and the record and "\n", computed with sha256sum.
	key := strings.TrimSuffix(filepath.Base(entries[0]), ".json")
	valid := []string{
		`{"v":2,"key":"` + key + `","content":"{\"title\":\"Job 5\",\"salary\":5}","finish_reason":"stop","reply_sha256":"30f339e7f657106aefda8ab895d7b00197dc24d1530cbec5f87850fb099bc928"}` + "\n",
		`{"v":2,"key":"` + key + `","content":"{\"title\":\"Job 6\",\"salary\":6}","finish_reason":"stop","reply_sha256":"5be17259340c909cadd8001c5f6a74c06e609445a07a8b1f84919ea528bc98be"}` + "\n",
	}
	original, err := os.ReadFile(entries[0])
	if err != nil {
		t.Fatal(err)
	}
	// Which of the two records the entry belongs to.
	index := 0
	switch string(original) {
	case valid[0]:
	case valid[1]:
		index = 1
	default:
		t.Fatalf("the entry is not in the expected form: %q", original)
	}
	other, err := os.ReadFile(entries[1])
	if err != nil {
		t.Fatal(err)
	}
	const notAnEntry, digest = "is not a datagen cache entry", "does not match its digest"
	unusable := []struct {
		name    string
		content string
		problem string
	}{
		{"cut off", `{"v":2,"content":"{\"title\":\"Jo`, notAnEntry},
		{"only a version", `{"v":2}`, notAnEntry},
		{"another program's file", "[general]\nname = notes\n", notAnEntry},
		{"the entry of another key", string(other), "is the entry of another key"},
		{"content altered after it was stored", strings.Replace(string(original), "Job", "Gob", 1), digest},
		// Read as it stands, this entry would turn an accepted record into a reject.
		{"finish reason altered after it was stored", strings.Replace(string(original), `"finish_reason":"stop"`, `"finish_reason":"length"`, 1), digest},
		{"finish reason emptied after it was stored", strings.Replace(string(original), `"finish_reason":"stop"`, `"finish_reason":""`, 1), notAnEntry},
		// One byte over the cap of 6 × 8 MiB + 1 KiB.
		{"larger than any entry", string(original) + strings.Repeat(" ", 50332672+1-len(original)), "is larger than 50332672 bytes"},
	}
	inCache := filepath.Join(key[:2], key+".json")
	requests := 2
	for _, tc := range unusable {
		if tc.content == string(original) {
			t.Fatalf("%s: the case changes nothing", tc.name)
		}
		if err := os.WriteFile(entries[0], []byte(tc.content), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err := s.run(1)
		if want := fmt.Sprintf("record %d: cache: entry %s %s; remove it and run again", index, inCache, tc.problem); err == nil || err.Error() != want {
			t.Fatalf("%s: err = %v, want %q", tc.name, err, want)
		}
		if f.count() != requests {
			t.Errorf("%s: %d requests in total, want %d: none for a record whose entry cannot be used", tc.name, f.count(), requests)
		}
		if data, err := os.ReadFile(entries[0]); err != nil || string(data) != tc.content {
			t.Errorf("%s: the run changed the file: %v, %.200q", tc.name, err, data)
		}
		if got := len(s.entries()); got != 2 {
			t.Errorf("%s: %d files in the cache, want the 2 that were there", tc.name, got)
		}
		if got := s.dataset(); got != first {
			t.Errorf("%s: the failed run changed the dataset:\n got %q\nwant %q", tc.name, got, first)
		}

		// Removed, as the error says: the next run asks for that one record again.
		if err := os.Remove(entries[0]); err != nil {
			t.Fatal(err)
		}
		summary := s.mustRun(1)
		requests++
		if f.count() != requests || summary != (Summary{Records: 2, Accepted: 2, Calls: 1, CacheHits: 1}) {
			t.Errorf("%s: after the removal: summary %+v after %d requests, want 1 call, 1 cache hit and %d requests", tc.name, summary, f.count(), requests)
		}
		if got := s.dataset(); got != first {
			t.Errorf("%s: the dataset changed:\n got %q\nwant %q", tc.name, got, first)
		}
		if data, err := os.ReadFile(entries[0]); err != nil || string(data) != string(original) {
			t.Errorf("%s: the entry stored again differs: %v, %.200q", tc.name, err, data)
		}
	}

	// A directory where the entry belongs is no different.
	if err := os.Remove(entries[0]); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(entries[0], 0o755); err != nil {
		t.Fatal(err)
	}
	_, err = s.run(1)
	if want := fmt.Sprintf("record %d: cache: entry %s is not a regular file; remove it and run again", index, inCache); err == nil || err.Error() != want {
		t.Errorf("a directory at the entry's name: err = %v, want %q", err, want)
	}
	if info, err := os.Stat(entries[0]); err != nil || !info.IsDir() {
		t.Errorf("the directory is gone: %v", err)
	}
	if f.count() != requests {
		t.Errorf("%d requests in total, want %d", f.count(), requests)
	}
}

// literal is a completion whose content is sent as written: it must need no escape.
func literal(content string) string {
	return `{"choices":[{"message":{"content":"` + content + `"},"finish_reason":"stop"}]}`
}

func TestLargestReplyIsCachedAndReadBack(t *testing.T) {
	const limit = 8 << 20
	// Every "<" is one byte in the response and six in the cache entry: no reply within the limit makes a larger entry.
	// The 63 bytes are the response's text around the content.
	var size atomic.Int64
	size.Store(limit)
	f := newFake(t, func(c call) (int, string) { return 200, literal(strings.Repeat("<", int(size.Load())-63)) })
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`))
	if got := len(literal(strings.Repeat("<", limit-63))); got != limit {
		t.Fatalf("the response is %d bytes, want exactly %d", got, limit)
	}
	if summary, want := s.mustRun(1), (Summary{Records: 1, Rejected: 1, Calls: 1}); summary != want {
		t.Fatalf("summary %+v, want %+v", summary, want)
	}
	entries := s.entries()
	if len(entries) != 1 {
		t.Fatalf("%d cache entries, want 1", len(entries))
	}
	// 6 bytes for each of the 8 MiB less the 63 bytes around the content, and the 199 bytes of the entry's other text: 50331469, under the cap of 50332672.
	if info, err := os.Stat(entries[0]); err != nil || info.Size() != 50331469 {
		t.Errorf("the entry: %v, %d bytes; want 50331469", err, info.Size())
	}
	first := s.dataset()
	// The reply is read back whole: the reject line carries all of it.
	if !strings.HasSuffix(first[1], `,"raw":"`+strings.Repeat("<", limit-63)+`"}`+"\n") {
		t.Errorf("rejects.jsonl does not end with the reply of %d bytes", limit-63)
	}
	if summary, want := s.mustRun(1), (Summary{Records: 1, Rejected: 1, CacheHits: 1}); summary != want || f.count() != 1 {
		t.Errorf("the rerun: summary %+v after %d requests, want %+v after 1", summary, f.count(), want)
	}
	if got := s.dataset(); got != first {
		t.Error("the rerun wrote other bytes")
	}

	// One byte more is refused, and nothing of it is cached.
	size.Store(limit + 1)
	over := newSpace(t)
	over.write(recipeText(f.URL, `"seed": 1, "prompt": "Write a job posting.", "per_input": 1`))
	_, err := over.run(1)
	if err == nil || !strings.Contains(err.Error(), "record 0: ") || !strings.Contains(err.Error(), "response is larger than 8388608 bytes") {
		t.Fatalf("a response of %d bytes: err = %v", limit+1, err)
	}
	if got := over.entries(); len(got) != 0 {
		t.Errorf("the oversized reply was cached: %v", got)
	}
	if f.count() != 2 {
		t.Errorf("%d requests, want 2: an oversized response is not asked for again", f.count())
	}
}

// errNetworkPath refuses a junction to a network path: the shell cannot work in one and would make it elsewhere.
var errNetworkPath = errors.New("no junction to a network path")

// junction makes name lead to the directory target. No path reaches the shell: mklink runs in the target's parent on two names from this file, and the junction is moved to its place.
func junction(target, name string) error {
	const made = "junction-in-the-making"
	dir := filepath.Dir(target)
	if strings.HasPrefix(dir, `\\`) {
		return errNetworkPath
	}
	// /d: no AutoRun command runs first and moves the shell elsewhere.
	cmd := exec.Command("cmd", "/d", "/c", "mklink", "/J", made, filepath.Base(target))
	cmd.Dir = dir
	if err := cmd.Run(); err != nil {
		return err
	}
	return os.Rename(filepath.Join(cmd.Dir, made), name)
}

func TestJunctionIsMadeUnderAFolderNamedWithAnAmpersand(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("the junction is the fallback on Windows only")
	}
	// The shell ends a command at "&" and fills in "%NAME%": the helper works only while no path reaches it.
	t.Setenv("DATAGEN_JUNCTION_TEST", "filled in")
	base := filepath.Join(t.TempDir(), "this & that %DATAGEN_JUNCTION_TEST%")
	// The link goes to another folder than its target's, as the callers place it.
	target, name := filepath.Join(base, "there", "target"), filepath.Join(base, "here", "link")
	if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(target, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(target, "inside.txt"), []byte("reached\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := junction(target, name); err != nil {
		t.Fatalf("junction: %v", err)
	}
	if data, err := os.ReadFile(filepath.Join(name, "inside.txt")); err != nil || string(data) != "reached\n" {
		t.Errorf("through the junction: %q, %v; want the file of its target", data, err)
	}
	// Moved to its place: nothing of the making is left beside the target.
	entries, err := os.ReadDir(filepath.Dir(target))
	if err != nil || len(entries) != 1 {
		t.Errorf("the target's folder holds %d entries (%v), want the target alone", len(entries), err)
	}
	for _, remote := range []string{`\\server\share\folder\target`, "//server/share/folder/target"} {
		if err := junction(remote, filepath.Join(base, "here", "remote")); !errors.Is(err, errNetworkPath) {
			t.Errorf("junction(%q) = %v, want the refusal of a network path", remote, err)
		}
	}
}

// plantLink makes name lead to the directory target: a symbolic link, or a junction on Windows without that privilege.
func plantLink(t *testing.T, target, name string) {
	t.Helper()
	err := os.Symlink(target, name)
	if err == nil {
		return
	}
	if runtime.GOOS == "windows" && junction(target, name) == nil {
		return
	}
	t.Skipf("no link can be created here: %v", err)
}

func TestOutputPathThatLeadsElsewhereAfterTheStartIsNotFollowed(t *testing.T) {
	base := t.TempDir()
	checked, elsewhere := filepath.Join(base, "checked"), filepath.Join(base, "elsewhere")
	for _, dir := range []string{filepath.Join(checked, "out"), filepath.Join(elsewhere, "out")} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	precious := filepath.Join(elsewhere, "out", "notes.txt")
	if err := os.WriteFile(precious, []byte("not ours\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(base, "link")
	plantLink(t, checked, link)

	// While the first reply is on its way, the path of the output directory is made to lead to another directory.
	var once sync.Once
	var swapErr error
	f := newFake(t, func(c call) (int, string) {
		once.Do(func() {
			if swapErr = os.Remove(link); swapErr == nil {
				swapErr = os.Symlink(elsewhere, link)
				if swapErr != nil && runtime.GOOS == "windows" {
					swapErr = junction(elsewhere, link)
				}
			}
		})
		return good(c)
	})
	s := newSpace(t)
	s.out = filepath.Join(link, "out")
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 2`))
	summary, err := s.run(1)
	if swapErr != nil {
		t.Fatalf("the test could not change the link: %v", swapErr)
	}
	if err != nil || summary != (Summary{Records: 2, Accepted: 2, Calls: 2}) {
		t.Fatalf("Run = %+v, %v", summary, err)
	}
	// The dataset is in the directory that was checked before the first call.
	s.out = filepath.Join(checked, "out")
	if got := s.outNames(); !reflect.DeepEqual(got, []string{"data.jsonl", "manifest.json", "rejects.jsonl"}) {
		t.Errorf("the directory that was checked holds %v, want the dataset", got)
	}
	if got := s.file("data.jsonl"); got != "{\"title\":\"Job 0\",\"salary\":0}\n{\"title\":\"Job 1\",\"salary\":1}\n" {
		t.Errorf("data.jsonl = %q", got)
	}
	s.complete()
	// Where the path leads by now, nothing was written.
	s.out = filepath.Join(link, "out")
	if got := s.outNames(); !reflect.DeepEqual(got, []string{"notes.txt"}) {
		t.Errorf("the directory the path leads to now holds %v, want only its own file", got)
	}
	if data, err := os.ReadFile(precious); err != nil || string(data) != "not ours\n" {
		t.Errorf("the file there changed: %v, %q", err, data)
	}
}

// goodChoice is the choice that record 0 of seed 0 is accepted from.
const goodChoice = `{"message":{"content":"{\"title\":\"Job 0\",\"salary\":0}"},"finish_reason":"stop"}`

func TestInvalidEnvelopesAreErrorsAndNeverCached(t *testing.T) {
	cases := []struct {
		name string
		body string
		want string
	}{
		{"a null choice", `{"choices":[null]}`, "response's first choice is null"},
		{"a choice without a message", `{"choices":[{"index":0,"finish_reason":"stop"}]}`, "response's first choice has no message"},
		{"a choice without a finish_reason", `{"choices":[{"index":0,"message":{"role":"assistant","content":"{\"title\":\"Job 0\",\"salary\":0}"}}]}`, "response's first choice has no finish_reason"},
		// A decoder that keeps the last of two members would cache the second of each pair as the reply.
		{"choices twice", `{"choices":[{"message":{"content":"{}"},"finish_reason":"length"}],"choices":[{"message":{"content":"{\"title\":\"Job 0\",\"salary\":0}"},"finish_reason":"stop"}]}`, "response: $.choices: duplicate member"},
		{"finish_reason twice", `{"choices":[{"message":{"content":"{\"title\":\"Job 0\",\"salary\":0}"},"finish_reason":"length","finish_reason":"stop"}]}`, "response: $.choices[0].finish_reason: duplicate member"},
		{"content twice", `{"choices":[{"message":{"content":"{}","content":"{\"title\":\"Job 0\",\"salary\":0}"},"finish_reason":"stop"}]}`, "response: $.choices[0].message.content: duplicate member"},
		// The first choice is a good reply; what follows it makes the response no completion.
		{"a second choice that is a string", `{"choices":[` + goodChoice + `,"b"]}`, "response is not a chat completion in JSON"},
		{"a second choice that is a number", `{"choices":[` + goodChoice + `,7]}`, "response is not a chat completion in JSON"},
		{"a second choice with a finish_reason that is no string", `{"choices":[` + goodChoice + `,{"message":{"content":"{}"},"finish_reason":0}]}`, "response is not a chat completion in JSON"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var healed atomic.Bool
			f := newFake(t, func(c call) (int, string) {
				if healed.Load() {
					return good(c)
				}
				return 200, tc.body
			})
			s := newSpace(t)
			s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`))
			_, err := s.run(4)
			if err == nil || !strings.Contains(err.Error(), "record 0: ") || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want record 0 and %q", err, tc.want)
			}
			if f.count() != 1 {
				t.Errorf("%d requests, want 1: the same server would send the same envelope again", f.count())
			}
			if got := s.entries(); len(got) != 0 {
				t.Errorf("the envelope was cached: %v", got)
			}
			if got := s.outNames(); len(got) != 0 {
				t.Errorf("the failed run left %v in the output directory", got)
			}

			healed.Store(true)
			if summary := s.mustRun(4); summary != (Summary{Records: 1, Accepted: 1, Calls: 1}) {
				t.Errorf("after the server healed: summary %+v, want the record asked for again", summary)
			}
			if f.count() != 2 {
				t.Errorf("%d requests in total, want 2", f.count())
			}
		})
	}
}

func TestEnvelopeBeyondARecordsLimitsIsAReplyLikeAnyOther(t *testing.T) {
	// A number out of a record's range and nesting deeper than a record's, both in members the reply is not read from.
	f := newFake(t, func(c call) (int, string) {
		return 200, `{"created":1e401,"timings":` + strings.Repeat("[", 600) + strings.Repeat("]", 600) + `,"choices":[` + goodChoice + `]}`
	})
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`))
	if summary, want := s.mustRun(1), (Summary{Records: 1, Accepted: 1, Calls: 1}); summary != want {
		t.Errorf("summary %+v, want %+v", summary, want)
	}
	if got := s.file("data.jsonl"); got != "{\"title\":\"Job 0\",\"salary\":0}\n" {
		t.Errorf("data.jsonl = %q", got)
	}
	if summary, want := s.mustRun(1), (Summary{Records: 1, Accepted: 1, CacheHits: 1}); summary != want || f.count() != 1 {
		t.Errorf("the rerun: summary %+v after %d requests, want %+v after 1", summary, f.count(), want)
	}
}

func TestValidEnvelopeWithoutUsableContentIsACachedReject(t *testing.T) {
	f := newFake(t, func(c call) (int, string) {
		switch c.Seed {
		case 0:
			return 200, `{"choices":[{"message":{"role":"assistant","content":null},"finish_reason":"stop"}]}`
		case 1:
			return 200, `{"choices":[{"message":{"role":"assistant"},"finish_reason":"tool_calls"}]}`
		}
		return 200, completion("", "stop")
	})
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 3`))
	want := Summary{Records: 3, Rejected: 3, Calls: 3}
	if summary := s.mustRun(1); summary != want {
		t.Errorf("summary %+v, want %+v", summary, want)
	}
	wantRejects := `{"index":0,"filter":"complete","reason":"content is empty","raw":""}
{"index":1,"filter":"complete","reason":"finish_reason is \"tool_calls\", not \"stop\"","raw":""}
{"index":2,"filter":"complete","reason":"content is empty","raw":""}
`
	if got := s.file("rejects.jsonl"); got != wantRejects {
		t.Errorf("rejects.jsonl:\n got %q\nwant %q", got, wantRejects)
	}
	// They are replies, so the rerun does not pay for them again.
	want.Calls, want.CacheHits = 0, 3
	if summary := s.mustRun(1); summary != want || f.count() != 3 {
		t.Errorf("the rerun: summary %+v after %d requests, want %+v after 3", summary, f.count(), want)
	}
}

func TestRepliesADecoderWouldMisreadAreRejected(t *testing.T) {
	f := newFake(t, func(c call) (int, string) {
		switch c.Seed {
		case 0:
			// A decoder keeps the last salary and would accept this; data.jsonl would get both.
			return 200, completion(`{"title":"Welder","salary":-1,"salary":30000}`, "stop")
		case 1:
			return 200, completion(`{"title":"Baker","salary":2e9999999}`, "stop")
		}
		return good(c)
	})
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 3`))
	if summary, want := s.mustRun(1), (Summary{Records: 3, Accepted: 1, Rejected: 2, Calls: 3}); summary != want {
		t.Errorf("summary %+v, want %+v", summary, want)
	}
	if got, want := s.file("data.jsonl"), "{\"title\":\"Job 2\",\"salary\":2}\n"; got != want {
		t.Errorf("data.jsonl = %q, want %q", got, want)
	}
	wantRejects := `{"index":0,"filter":"schema","reason":"$.salary: duplicate member","raw":"{\"title\":\"Welder\",\"salary\":-1,\"salary\":30000}"}
{"index":1,"filter":"schema","reason":"$.salary: number 2e9999999 is out of range","raw":"{\"title\":\"Baker\",\"salary\":2e9999999}"}
`
	if got := s.file("rejects.jsonl"); got != wantRejects {
		t.Errorf("rejects.jsonl:\n got %q\nwant %q", got, wantRejects)
	}
}

func TestBadRequestFailsAtOnceAndIsNotCached(t *testing.T) {
	var healed atomic.Bool
	f := newFake(t, func(c call) (int, string) {
		if healed.Load() {
			return good(c)
		}
		return 400, `{"error":{"message":"the schema is not supported"}}`
	})
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`))
	_, err := s.run(4)
	if err == nil {
		t.Fatal("no error")
	}
	if !strings.Contains(err.Error(), "HTTP 400") || !strings.Contains(err.Error(), "the schema is not supported") {
		t.Errorf("error %q lacks the status or the server's message", err)
	}
	if f.count() != 1 {
		t.Errorf("%d requests, want 1: a 400 is not retried", f.count())
	}
	if got := s.entries(); len(got) != 0 {
		t.Errorf("the failed call was cached: %v", got)
	}

	healed.Store(true)
	if summary := s.mustRun(4); summary.Calls != 1 || summary.CacheHits != 0 {
		t.Errorf("summary %+v, want the record asked for again", summary)
	}
}

func TestUnavailableIsRetried(t *testing.T) {
	f := newFake(t, func(c call) (int, string) {
		if c.N <= 2 {
			return 503, "loading model"
		}
		return good(c)
	})
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`))
	summary := s.mustRun(4)
	if f.count() != 3 {
		t.Errorf("%d requests, want 3", f.count())
	}
	if want := (Summary{Records: 1, Accepted: 1, Calls: 1}); summary != want {
		t.Errorf("summary %+v, want %+v: retries are not extra calls", summary, want)
	}
}

func TestRetriesRunOutAndNothingIsCached(t *testing.T) {
	f := newFake(t, func(c call) (int, string) { return 503, "loading model" })
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`))
	_, err := s.run(4)
	if err == nil || !strings.Contains(err.Error(), "HTTP 503") {
		t.Fatalf("err = %v", err)
	}
	if f.count() != 4 {
		t.Errorf("%d requests, want 4", f.count())
	}
	if got := s.entries(); len(got) != 0 {
		t.Errorf("the failed call was cached: %v", got)
	}
}

func TestOtherFilesInTheOutputDirectoryAreKept(t *testing.T) {
	f := newFake(t, good)
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`))
	if err := os.MkdirAll(s.out, 0o755); err != nil {
		t.Fatal(err)
	}
	// None of these is the tool's: not the notes, not a folder, not the files under names that look like the tool's.
	others := map[string]string{
		"notes.txt":               "not ours\n",
		"data.json":               "{\"theirs\":true}\n",
		".datagen-data.jsonl.tmp": "left by something else\n",
		".datagen-publish.lock":   "not a lock\n",
	}
	for name, content := range others {
		if err := os.WriteFile(filepath.Join(s.out, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Mkdir(filepath.Join(s.out, "archive"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(s.out, "archive", "data.jsonl"), []byte("{\"theirs\":true}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	want := []string{".datagen-data.jsonl.tmp", ".datagen-publish.lock", "archive", "data.json", "data.jsonl", "manifest.json", "notes.txt", "rejects.jsonl"}
	// Twice: the first run publishes beside them, the second finds its own dataset there.
	for run := 1; run <= 2; run++ {
		s.mustRun(1)
		if got := s.outNames(); !reflect.DeepEqual(got, want) {
			t.Errorf("run %d: the output directory holds %v, want %v", run, got, want)
		}
		for name, content := range others {
			if got := s.file(name); got != content {
				t.Errorf("run %d: %s = %q", run, name, got)
			}
		}
		if got := s.file(filepath.Join("archive", "data.jsonl")); got != "{\"theirs\":true}\n" {
			t.Errorf("run %d: archive/data.jsonl = %q", run, got)
		}
		if got := s.file("data.jsonl"); got != "{\"title\":\"Job 0\",\"salary\":0}\n" {
			t.Errorf("run %d: data.jsonl = %q", run, got)
		}
		s.complete()
	}
}

func TestFilesTheToolDidNotWriteAreRefusedBeforeAnyRequest(t *testing.T) {
	f := newFake(t, good)
	cases := []struct {
		name  string
		files map[string]string
		want  string
	}{
		{"data.jsonl without a manifest", map[string]string{"data.jsonl": "{\"theirs\":1}\n{\"theirs\":2}\n"}, "data.jsonl without a datagen manifest.json"},
		{"rejects.jsonl without a manifest", map[string]string{"rejects.jsonl": "theirs\n"}, "rejects.jsonl without a datagen manifest.json"},
		{"a manifest of another tool", map[string]string{"manifest.json": `{"name":"A web app","start_url":"/"}`, "data.jsonl": "{\"theirs\":1}\n"}, "manifest.json is not a datagen manifest"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newSpace(t)
			s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`))
			if err := os.MkdirAll(s.out, 0o755); err != nil {
				t.Fatal(err)
			}
			tc.files["notes.txt"] = "not ours\n"
			for name, content := range tc.files {
				if err := os.WriteFile(filepath.Join(s.out, name), []byte(content), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			before := s.outNames()
			_, err := s.run(1)
			if want := "output directory: the directory holds files this tool did not write: " + tc.want + elsewhereText; err == nil || err.Error() != want {
				t.Errorf("err = %v, want %q", err, want)
			}
			for name, content := range tc.files {
				if got := s.file(name); got != content {
					t.Errorf("%s changed to %q", name, got)
				}
			}
			if got := s.outNames(); !reflect.DeepEqual(got, before) {
				t.Errorf("the output directory changed from %v to %v", before, got)
			}
			if got := s.entries(); len(got) != 0 {
				t.Errorf("something was cached: %v", got)
			}
		})
	}

	// A directory where one of the three files should be.
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`))
	if err := os.MkdirAll(filepath.Join(s.out, "manifest.json"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := s.run(1); err == nil || err.Error() != "output directory: manifest.json exists and is not a regular file" {
		t.Errorf("a directory at manifest.json: err = %v", err)
	}
	if f.count() != 0 {
		t.Errorf("%d requests were made for directories that were refused", f.count())
	}
}

func TestWritePhaseReadsEveryReplyFromTheCache(t *testing.T) {
	f := newFake(t, good)
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 3`))
	rec, err := recipe.Load(s.recipe)
	if err != nil {
		t.Fatal(err)
	}
	store, err := cache.Open(s.cache)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	keys, _, err := fetch(context.Background(), rec, store, fastClient(), 1)
	if err != nil {
		t.Fatal(err)
	}
	// fetch hands over keys, not replies: each is the name of its record's cache entry.
	for i, key := range keys {
		entry, ok, err := store.Get(key)
		if want := record(int64(i)); err != nil || !ok || entry.Content != want || entry.FinishReason != "stop" {
			t.Fatalf("the entry of key %d = %+v, %v, %v; want content %s", i, entry, ok, err, want)
		}
	}
	// Record 1's entry is damaged between the two phases: the run fails as it would have before them.
	inCache := filepath.Join(keys[1][:2], keys[1]+".json")
	if err := os.WriteFile(filepath.Join(s.cache, inCache), []byte("not an entry\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err = write(context.Background(), rec, store, keys, s.dir(rec))
	if want := "record 1: cache: entry " + inCache + " is not a datagen cache entry; remove it and run again"; err == nil || err.Error() != want {
		t.Fatalf("err = %v, want %q", err, want)
	}
	if data, err := os.ReadFile(filepath.Join(s.cache, inCache)); err != nil || string(data) != "not an entry\n" {
		t.Errorf("the write phase changed the damaged entry: %v, %q", err, data)
	}
	if got := s.outNames(); len(got) != 0 {
		t.Errorf("the failed write left %v in the output directory", got)
	}
	// Then it goes missing.
	if err := os.Remove(filepath.Join(s.cache, inCache)); err != nil {
		t.Fatal(err)
	}
	_, err = write(context.Background(), rec, store, keys, s.dir(rec))
	if err == nil || err.Error() != "record 1: its reply is no longer in the cache" {
		t.Fatalf("err = %v, want the missing entry of record 1", err)
	}
	if got := s.outNames(); len(got) != 0 {
		t.Errorf("the failed write left %v in the output directory", got)
	}
	// An interrupt is seen before each record is read: the run stops there, not at the missing entry.
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = write(cancelled, rec, store, keys, s.dir(rec))
	if err == nil || err.Error() != "interrupted; every reply is cached and nothing was published" {
		t.Errorf("write after an interrupt: err = %v", err)
	}
	if got := s.outNames(); len(got) != 0 {
		t.Errorf("the interrupted write left %v in the output directory", got)
	}
	if f.count() != 3 {
		t.Errorf("%d requests, want 3: the write phase asks the model for nothing", f.count())
	}
}

func TestLongestModelIDAndEndpointGiveAManifestTheNextRunAccepts(t *testing.T) {
	f := newFake(t, good)
	s := newSpace(t)
	// 2048 bytes with the "/v1" that recipeText appends, and a model id of 256 characters that JSON writes as six bytes each.
	base := f.URL + "/" + strings.Repeat("a", 2048-len(f.URL)-len("/")-len("/v1"))
	text := recipeText(base, `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`)
	if strings.Count(text, `"id": "gpt-oss-20b"`) != 1 {
		t.Fatal("the recipe does not name its model as the test expects")
	}
	s.write(strings.Replace(text, `"id": "gpt-oss-20b"`, `"id": "`+strings.Repeat(`\u0001`, 256)+`"`, 1))
	if summary, want := s.mustRun(1), (Summary{Records: 1, Accepted: 1, Calls: 1}); summary != want {
		t.Fatalf("summary %+v, want %+v", summary, want)
	}
	if calls := f.seen(); len(calls) != 1 || len(calls[0].Path) != 2048-len(f.URL)+len("/chat/completions") {
		t.Fatalf("the server saw %d requests, want one at the long path", len(calls))
	}
	if got := s.file("manifest.json"); !strings.Contains(got, strings.Repeat(`\u0001`, 256)) || !strings.Contains(got, base+"/v1") {
		t.Errorf("the manifest lacks the model id or the endpoint:\n%s", got)
	}
	// The run reads its own manifest back to know the dataset as its own.
	if summary, want := s.mustRun(1), (Summary{Records: 1, Accepted: 1, CacheHits: 1}); summary != want {
		t.Errorf("the rerun: summary %+v, want %+v", summary, want)
	}
	s.complete()
}

func TestPathsWithSpaces(t *testing.T) {
	f := newFake(t, good)
	dir := t.TempDir()
	s := &space{
		t:      t,
		recipe: filepath.Join(dir, "my recipes", "job postings v1.json"),
		out:    filepath.Join(dir, "my data sets", "run 1"),
		cache:  filepath.Join(dir, "model cache", "local model"),
	}
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 2`))
	// More slots than records must work too.
	summary := s.mustRun(16)
	if want := (Summary{Records: 2, Accepted: 2, Calls: 2}); summary != want {
		t.Errorf("summary %+v, want %+v", summary, want)
	}
	if got := s.file("data.jsonl"); got != "{\"title\":\"Job 0\",\"salary\":0}\n{\"title\":\"Job 1\",\"salary\":1}\n" {
		t.Errorf("data.jsonl = %q", got)
	}
	if got := len(s.entries()); got != 2 {
		t.Errorf("%d cache entries, want 2", got)
	}
	if summary := s.mustRun(16); summary.CacheHits != 2 || f.count() != 2 {
		t.Errorf("the rerun: summary %+v after %d requests", summary, f.count())
	}
}

func TestRecipeIsRefusedBeforeAnyRequest(t *testing.T) {
	f := newFake(t, good)
	valid := recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting for a {{role}}.", "inputs": [{"role": "welder"}, {"role": "baker"}]`)
	swap := func(old, replacement string) string {
		t.Helper()
		if strings.Count(valid, old) != 1 {
			t.Fatalf("%q is not in the recipe exactly once", old)
		}
		return strings.Replace(valid, old, replacement, 1)
	}
	cases := []struct {
		name string
		text string
		want string
	}{
		{"an unknown field", swap(`"seed": 0,`, `"seed": 0, "retries": 9,`), `unknown field "retries"`},
		{"an unknown kind", swap(`"kind": "record"`, `"kind": "poem"`), `unknown kind "poem"`},
		{"a kind planned for later", swap(`"kind": "record"`, `"kind": "task"`), "kind task is not built yet"},
		{"a placeholder without a value", swap(`{"role": "baker"}`, `{"trade": "baker"}`), "input 1 has no value for {{role}}"},
		{"an unsupported schema keyword", swap(`"minLength":3`, `"minLength":3,"pattern":"^J"`), `schema /properties/title: keyword "pattern" is not supported`},
		{"an endpoint that is no URL", swap(f.URL+"/v1", "localhost"), "endpoint must be an absolute http or https URL"},
		{"max_tokens zero", swap(`"max_tokens": 64`, `"max_tokens": 0`), "sampling.max_tokens must be positive"},
		{"no model file hash", swap(`, "file_sha256": "00000000000000000000000000000000000000000000000000000000000000AA"`, ``), "model.file_sha256 is missing"},
		{"a model file hash that is no SHA-256", swap(`00000000000000000000000000000000000000000000000000000000000000AA`, `sha256:00AA`), "model.file_sha256 must be 64 hex characters"},
		{"an endpoint without a path", swap(f.URL+"/v1", f.URL), "endpoint must include the API base path, such as /v1"},
		{"template arguments", swap(`"seed": 0,`, `"seed": 0, "chat_template_kwargs": {"enable_thinking": true},`), `unknown field "chat_template_kwargs"`},
		{"a member twice in the file", swap(`"seed": 0,`, `"seed": 0, "seed": 1,`), "$.seed: duplicate member"},
		{"a keyword twice in the schema", swap(`"minLength":3`, `"minLength":3,"minLength":0`), "$.schema.properties.title.minLength: duplicate member"},
		{"a number out of range in the schema", swap(`"minimum":0`, `"minimum":-1e9999999`), "$.schema.properties.salary.minimum: number -1e9999999 is out of range"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newSpace(t)
			s.write(tc.text)
			_, err := s.run(4)
			if err == nil {
				t.Fatal("the recipe was accepted")
			}
			if !strings.Contains(err.Error(), tc.want) || !strings.Contains(err.Error(), s.recipe) {
				t.Errorf("error %q, want it to name the file and contain %q", err, tc.want)
			}
			if _, statErr := os.Stat(s.out); !os.IsNotExist(statErr) {
				t.Errorf("the output directory was created for a refused recipe")
			}
		})
	}
	// The valid recipe does run: the cases above differ from it by one thing each.
	s := newSpace(t)
	s.write(valid)
	s.mustRun(4)
	if f.count() != 2 {
		t.Errorf("%d requests in total, want 2: none for the refused recipes", f.count())
	}
}

func TestUnusableDirectoriesFailBeforeAnyRequest(t *testing.T) {
	f := newFake(t, good)
	file := filepath.Join(t.TempDir(), "a file")
	if err := os.WriteFile(file, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	members := `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`

	s := newSpace(t)
	s.write(recipeText(f.URL, members))
	s.out = file
	if _, err := s.run(4); err == nil || !strings.HasPrefix(err.Error(), "output directory: ") {
		t.Errorf("a file as the output directory: err = %v", err)
	}

	s = newSpace(t)
	s.write(recipeText(f.URL, members))
	s.cache = file
	if _, err := s.run(4); err == nil || !strings.HasPrefix(err.Error(), "cache directory: ") {
		t.Errorf("a file as the cache directory: err = %v", err)
	}

	s = newSpace(t)
	s.write(recipeText(f.URL, members))
	if _, err := Run(context.Background(), Options{Recipe: s.recipe, Out: s.out, Cache: s.cache, Parallel: 0}); err == nil {
		t.Error("parallel 0 was accepted")
	}
	if f.count() != 0 {
		t.Errorf("%d requests were made", f.count())
	}
	if data, err := os.ReadFile(file); err != nil || string(data) != "x" {
		t.Errorf("the file was touched: %q, %v", data, err)
	}
}

func TestRedirectIsNotFollowed(t *testing.T) {
	elsewhere := newFake(t, good)
	var count atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		count.Add(1)
		w.Header().Set("Location", elsewhere.URL+"/v1/chat/completions")
		w.WriteHeader(http.StatusTemporaryRedirect)
	}))
	defer srv.Close()
	s := newSpace(t)
	s.write(recipeText(srv.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`))
	_, err := s.run(4)
	if err == nil || !strings.Contains(err.Error(), "HTTP 307") {
		t.Fatalf("err = %v", err)
	}
	if elsewhere.count() != 0 {
		t.Errorf("the prompt went to the redirect target (%d requests)", elsewhere.count())
	}
	if count.Load() != 1 {
		t.Errorf("%d requests, want 1", count.Load())
	}
	if got := s.entries(); len(got) != 0 {
		t.Errorf("something was cached: %v", got)
	}
}

func TestOversizedResponseIsRefused(t *testing.T) {
	f := newFake(t, func(c call) (int, string) {
		return 200, completion(`{"title":"`+strings.Repeat("a", 2000)+`","salary":1}`, "stop")
	})
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 1`))
	client := fastClient()
	client.MaxBody = 1024
	_, err := s.runWith(context.Background(), 4, client)
	if err == nil || !strings.Contains(err.Error(), "response is larger than 1024 bytes") {
		t.Fatalf("err = %v", err)
	}
	if f.count() != 1 {
		t.Errorf("%d requests, want 1", f.count())
	}
	if got := s.entries(); len(got) != 0 {
		t.Errorf("the oversized reply was cached: %v", got)
	}
}

func TestFirstFatalErrorCancelsRequestsInFlight(t *testing.T) {
	slowArrived := make(chan struct{})
	f := newFake(t, func(c call) (int, string) {
		if c.Seed == 0 {
			close(slowArrived)
			// Answers only once the client has given up on it.
			select {
			case <-c.Gone:
			case <-time.After(20 * time.Second):
			}
			return good(c)
		}
		select {
		case <-slowArrived:
		case <-time.After(10 * time.Second):
		}
		return 400, "no"
	})
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 2`))
	start := time.Now()
	_, err := s.run(2)
	if err == nil || !strings.Contains(err.Error(), "record 1: ") || !strings.Contains(err.Error(), "HTTP 400") {
		t.Fatalf("err = %v, want the error of record 1", err)
	}
	if elapsed := time.Since(start); elapsed > 8*time.Second {
		t.Errorf("the run took %v: the request in flight was not cancelled", elapsed)
	}
	if got := s.entries(); len(got) != 0 {
		t.Errorf("a cancelled call was cached: %v", got)
	}
}

func TestCancelStopsTheRunAndKeepsWhatWasAnswered(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var healed atomic.Bool
	f := newFake(t, func(c call) (int, string) {
		if c.Seed == 0 || healed.Load() {
			return good(c)
		}
		// The interrupt arrives while record 1 is in flight.
		cancel()
		select {
		case <-c.Gone:
		case <-time.After(20 * time.Second):
		}
		return good(c)
	})
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 3`))
	start := time.Now()
	_, err := s.runWith(ctx, 1, fastClient())
	if err == nil || !strings.Contains(err.Error(), "interrupted") {
		t.Fatalf("err = %v, want an interrupted run", err)
	}
	if elapsed := time.Since(start); elapsed > 8*time.Second {
		t.Errorf("the run took %v to stop", elapsed)
	}
	if f.count() != 2 {
		t.Errorf("%d requests, want 2: no new request after the interrupt", f.count())
	}
	if got := len(s.entries()); got != 1 {
		t.Errorf("%d cache entries, want the one answered before the interrupt", got)
	}
	if got := s.outNames(); len(got) != 0 {
		t.Errorf("the interrupted run left %v in the output directory", got)
	}

	healed.Store(true)
	summary := s.mustRun(1)
	if want := (Summary{Records: 3, Accepted: 3, Calls: 2, CacheHits: 1}); summary != want {
		t.Errorf("after the restart: summary %+v, want %+v", summary, want)
	}
}

func TestRecipeWithNoRecords(t *testing.T) {
	f := newFake(t, good)
	s := newSpace(t)
	s.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 0`))
	summary := s.mustRun(4)
	if summary != (Summary{}) || f.count() != 0 {
		t.Errorf("summary %+v after %d requests, want nothing done", summary, f.count())
	}
	if s.file("data.jsonl") != "" || s.file("rejects.jsonl") != "" {
		t.Error("data.jsonl or rejects.jsonl is not empty")
	}
	wantFilters := `  "counts": {
    "records": 0,
    "accepted": 0,
    "rejected": 0
  },
  "filters": [
    {
      "name": "complete",
      "checked": 0,
      "rejected": 0,
      "acceptance_rate": null
    },
    {
      "name": "schema",
      "checked": 0,
      "rejected": 0,
      "acceptance_rate": null
    }
  ],
  "files": {
    "data.jsonl": {
      "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    },
    "rejects.jsonl": {
      "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    }
  }
}
`
	// Both hashes are the SHA-256 of no bytes at all.
	if got := s.file("manifest.json"); !strings.HasSuffix(got, wantFilters) {
		t.Errorf("manifest.json = %s", got)
	}
}
