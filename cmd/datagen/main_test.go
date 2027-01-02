package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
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
)

const usageLine = "usage: datagen run <recipe.json> -o <dir> [--parallel N] [--cache DIR]\n" +
	"       datagen judge <recipe.json> --in <dir> -o <dir> [--parallel N] [--cache DIR]\n" +
	"                     [--judge-endpoint URL] [--judge-model ID] [--judge-file-sha256 HEX] [--judge-family NAME]\n" +
	"       datagen calibrate <recipe.json> --in <dir> --labels <file> [--judged <dir>]\n" +
	"       datagen corpus -o <corpus.jsonl> [--max-chars N] <file.md | dir>...\n" +
	"       datagen diff <old-dir> <new-dir> [-o <report.json>]\n" +
	"       datagen nightly <recipe.json> --root <dir> --date YYYY-MM-DD [--parallel N]\n"

func invoke(args ...string) (code int, stdout, stderr string) {
	var out, errOut bytes.Buffer
	code = run(context.Background(), args, &out, &errOut)
	return code, out.String(), errOut.String()
}

func TestArgumentErrors(t *testing.T) {
	cases := []struct {
		name       string
		args       []string
		wantStderr string
	}{
		{"no arguments", nil, usageLine},
		{"an unknown command", []string{"frobnicate"}, "datagen: unknown command \"frobnicate\"\n" + usageLine},
		{"no recipe", []string{"run"}, "datagen: expected one recipe file\n" + usageLine},
		{"no recipe but flags", []string{"run", "-o", "out"}, "datagen: expected one recipe file\n" + usageLine},
		{"two recipes", []string{"run", "a.json", "b.json", "-o", "out"}, "datagen: expected one recipe file\n" + usageLine},
		{"no output directory", []string{"run", "a.json"}, "datagen: -o <dir> is required\n" + usageLine},
		{"an empty output directory", []string{"run", "a.json", "-o", ""}, "datagen: -o <dir> is required\n" + usageLine},
		{"-o without a value", []string{"run", "a.json", "-o"}, "datagen: flag needs an argument: -o\n" + usageLine},
		{"parallel zero", []string{"run", "a.json", "-o", "out", "--parallel", "0"}, "datagen: --parallel must be at least 1\n" + usageLine},
		{"parallel negative", []string{"run", "a.json", "-o", "out", "--parallel=-2"}, "datagen: --parallel must be at least 1\n" + usageLine},
		{"an empty cache directory", []string{"run", "a.json", "-o", "out", "--cache", ""}, "datagen: --cache must not be empty\n" + usageLine},
		{"an unknown flag", []string{"run", "a.json", "-o", "out", "--retries", "9"}, "datagen: flag provided but not defined: -retries\n" + usageLine},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			code, stdout, stderr := invoke(tc.args...)
			if code != 2 || stdout != "" || stderr != tc.wantStderr {
				t.Errorf("exit %d, stdout %q, stderr %q; want exit 2 and stderr %q", code, stdout, stderr, tc.wantStderr)
			}
		})
	}

	code, stdout, stderr := invoke("run", "a.json", "-o", "out", "--parallel", "many")
	if code != 2 || stdout != "" || !strings.HasPrefix(stderr, "datagen: invalid value \"many\" for flag -parallel") || !strings.HasSuffix(stderr, "\n"+usageLine) {
		t.Errorf("--parallel many: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
}

func TestHelp(t *testing.T) {
	for _, args := range [][]string{{"help"}, {"-h"}, {"--help"}, {"run", "-h"}, {"run", "--help"}} {
		code, stdout, stderr := invoke(args...)
		if code != 0 || stdout != usageLine || stderr != "" {
			t.Errorf("%v: exit %d, stdout %q, stderr %q", args, code, stdout, stderr)
		}
	}
}

// modelServer answers every request with a record that carries the request's seed.
func modelServer(t *testing.T) (*httptest.Server, *atomic.Int64) {
	t.Helper()
	var count atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count.Add(1)
		body, _ := io.ReadAll(r.Body)
		var request struct {
			Seed int `json:"seed"`
		}
		json.Unmarshal(body, &request)
		content := fmt.Sprintf(`{"title":"Job %d"}`, request.Seed)
		if request.Seed == 12 {
			content = `{"title":12}`
		}
		json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{"message": map[string]any{"content": content}, "finish_reason": "stop"}},
		})
	}))
	t.Cleanup(srv.Close)
	return srv, &count
}

func writeRecipe(t *testing.T, path, endpoint, kind string) {
	t.Helper()
	writeRecipeOf(t, path, endpoint, kind, 3)
}

// writeRecipeOf asks for records with the seeds 10, 11 and so on.
func writeRecipeOf(t *testing.T, path, endpoint, kind string, records int) {
	t.Helper()
	text := `{
  "kind": "` + kind + `",
  "name": "postings",
  "endpoint": "` + endpoint + `/v1",
  "model": {"id": "gpt-oss-20b", "file_sha256": "00000000000000000000000000000000000000000000000000000000000000aa"},
  "sampling": {"max_tokens": 64},
  "seed": 10,
  "prompt": "Write a job posting.",
  "per_input": ` + strconv.Itoa(records) + `,
  "schema": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}
}`
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestRun(t *testing.T) {
	srv, count := modelServer(t)
	dir := t.TempDir()
	recipe := filepath.Join(dir, "postings.json")
	out := filepath.Join(dir, "out dir")
	cache := filepath.Join(dir, "cache dir")
	writeRecipe(t, recipe, srv.URL, "record")

	code, stdout, stderr := invoke("run", recipe, "-o", out, "--cache", cache, "--parallel", "2")
	if code != 0 || stderr != "" || stdout != "3 records, 2 accepted, 1 rejected, 3 model calls, 0 cache hits\n" {
		t.Fatalf("exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	data, err := os.ReadFile(filepath.Join(out, "data.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != "{\"title\":\"Job 10\"}\n{\"title\":\"Job 11\"}\n" {
		t.Errorf("data.jsonl = %q", data)
	}
	rejects, err := os.ReadFile(filepath.Join(out, "rejects.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if string(rejects) != `{"index":2,"filter":"schema","reason":"$.title: type: expected string, got integer","raw":"{\"title\":12}"}`+"\n" {
		t.Errorf("rejects.jsonl = %q", rejects)
	}
	names := []string{"data.jsonl", "manifest.json", "rejects.jsonl"}
	// A root's Lstat takes a file's identity now; os.Stat on Windows looks it up by path only when two are compared.
	outRoot, err := os.OpenRoot(out)
	if err != nil {
		t.Fatal(err)
	}
	defer outRoot.Close()
	written, texts := map[string]os.FileInfo{}, map[string]string{}
	for _, name := range names {
		info, err := outRoot.Lstat(name)
		if err != nil {
			t.Fatal(err)
		}
		text, err := os.ReadFile(filepath.Join(out, name))
		if err != nil {
			t.Fatal(err)
		}
		written[name], texts[name] = info, string(text)
	}
	// same fails the test unless the three files are the ones the first run wrote, and nothing is beside them.
	same := func(after string) {
		t.Helper()
		entries, err := os.ReadDir(out)
		if err != nil || len(entries) != len(names) {
			t.Errorf("%s: the dataset directory holds %d files (%v), want the three", after, len(entries), err)
		}
		for _, name := range names {
			info, err := outRoot.Lstat(name)
			if err != nil {
				t.Errorf("%s: %v", after, err)
				continue
			}
			if text, err := os.ReadFile(filepath.Join(out, name)); err != nil || string(text) != texts[name] {
				t.Errorf("%s: %s changed to %q (%v)", after, name, text, err)
			}
			if !os.SameFile(written[name], info) || !written[name].ModTime().Equal(info.ModTime()) {
				t.Errorf("%s: %s was written again", after, name)
			}
		}
	}

	// Flags before the recipe; the rerun is served from the cache and finds its dataset there, so it writes nothing.
	code, stdout, stderr = invoke("run", "--cache="+cache, "-o", out, recipe)
	if code != 0 || stderr != "" || stdout != "3 records, 2 accepted, 1 rejected, 0 model calls, 3 cache hits\n" {
		t.Errorf("rerun: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	same("after the rerun")

	// A changed recipe is another dataset: refused in this directory before any request, with what to do.
	changed := filepath.Join(dir, "more postings.json")
	writeRecipeOf(t, changed, srv.URL, "record", 4)
	code, stdout, stderr = invoke("run", changed, "-o", out, "--cache", cache)
	if want := "datagen: output directory: the directory holds another dataset: manifest.json is another recipe's; use a new directory, or remove data.jsonl, rejects.jsonl and manifest.json\n"; code != 1 || stdout != "" || stderr != want {
		t.Errorf("a changed recipe: exit %d, stdout %q, stderr %q; want exit 1 and stderr %q", code, stdout, stderr, want)
	}
	same("after the refused run")
	if count.Load() != 3 {
		t.Errorf("%d requests in total, want 3", count.Load())
	}
	// In a new directory it asks only for the record the cache lacks.
	code, stdout, stderr = invoke("run", changed, "-o", filepath.Join(dir, "out 2"), "--cache", cache)
	if code != 0 || stderr != "" || stdout != "4 records, 3 accepted, 1 rejected, 1 model calls, 3 cache hits\n" {
		t.Errorf("a changed recipe in a new directory: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	same("after the run into another directory")
}

func TestRunFailsOnACacheEntryThatCannotBeUsed(t *testing.T) {
	srv, count := modelServer(t)
	dir := t.TempDir()
	recipe := filepath.Join(dir, "postings.json")
	out := filepath.Join(dir, "out")
	cache := filepath.Join(dir, "cache")
	writeRecipe(t, recipe, srv.URL, "record")
	if code, _, stderr := invoke("run", recipe, "-o", out, "--cache", cache, "--parallel", "1"); code != 0 {
		t.Fatalf("the first run: exit %d, stderr %q", code, stderr)
	}
	entries := cacheEntries(t, cache)
	if len(entries) != 3 {
		t.Fatalf("%d cache entries, want 3", len(entries))
	}
	for _, entry := range entries {
		if err := os.WriteFile(entry, []byte("not an entry\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// Record 0 is the first to be looked up; its entry is one of the three.
	code, stdout, stderr := invoke("run", recipe, "-o", out, "--cache", cache, "--parallel", "1")
	named := false
	for _, entry := range entries {
		inCache := filepath.Join(filepath.Base(filepath.Dir(entry)), filepath.Base(entry))
		named = named || stderr == "datagen: record 0: cache: entry "+inCache+" is not a datagen cache entry; remove it and run again\n"
	}
	if code != 1 || stdout != "" || !named {
		t.Errorf("exit %d, stdout %q, stderr %q; want exit 1 and one line naming the entry of record 0", code, stdout, stderr)
	}
	if count.Load() != 3 {
		t.Errorf("%d requests in total, want 3: none for an entry that cannot be used", count.Load())
	}
}

func TestRunDefaults(t *testing.T) {
	srv, _ := modelServer(t)
	dir := t.TempDir()
	t.Chdir(dir)
	writeRecipe(t, "postings.json", srv.URL, "record")
	code, stdout, stderr := invoke("run", "postings.json", "-o", "out")
	if code != 0 || stderr != "" || stdout != "3 records, 2 accepted, 1 rejected, 3 model calls, 0 cache hits\n" {
		t.Fatalf("exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	entries, err := filepath.Glob(filepath.Join(dir, ".cache", "*", "*.json"))
	if err != nil || len(entries) != 3 {
		t.Errorf("the default cache .cache holds %d entries (%v), want 3", len(entries), err)
	}
}

func TestRunFailuresAreOneLine(t *testing.T) {
	srv, count := modelServer(t)
	dir := t.TempDir()
	out := filepath.Join(dir, "out")
	cache := filepath.Join(dir, "cache")

	missing := filepath.Join(dir, "missing.json")
	code, stdout, stderr := invoke("run", missing, "-o", out, "--cache", cache)
	if code != 1 || stdout != "" || !strings.HasPrefix(stderr, "datagen: recipe: ") || strings.Count(stderr, "\n") != 1 {
		t.Errorf("a missing recipe: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}

	recipe := filepath.Join(dir, "poem.json")
	writeRecipe(t, recipe, srv.URL, "poem")
	code, stdout, stderr = invoke("run", recipe, "-o", out, "--cache", cache)
	if want := "datagen: recipe " + recipe + ": unknown kind \"poem\"\n"; code != 1 || stdout != "" || stderr != want {
		t.Errorf("an unknown kind: exit %d, stdout %q, stderr %q; want stderr %q", code, stdout, stderr, want)
	}

	recipe = filepath.Join(dir, "postings.json")
	writeRecipe(t, recipe, srv.URL, "record")
	file := filepath.Join(dir, "a file")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	code, stdout, stderr = invoke("run", recipe, "-o", file, "--cache", cache)
	if code != 1 || stdout != "" || !strings.HasPrefix(stderr, "datagen: output directory: ") || strings.Count(stderr, "\n") != 1 {
		t.Errorf("a file as output directory: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}

	// 404 is final, so the real client fails at once, without its retry delays.
	gone := httptest.NewServer(http.NotFoundHandler())
	defer gone.Close()
	writeRecipe(t, recipe, gone.URL, "record")
	code, stdout, stderr = invoke("run", recipe, "-o", out, "--cache", cache, "--parallel", "1")
	if code != 1 || stdout != "" || !strings.HasPrefix(stderr, "datagen: record 0: POST "+gone.URL+"/v1/chat/completions: HTTP 404") || strings.Count(stderr, "\n") != 1 {
		t.Errorf("a failing model: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	if count.Load() != 0 {
		t.Errorf("%d requests reached the model", count.Load())
	}
}

// buildCommand builds the binary a user runs, with the go tool on PATH.
func buildCommand(t *testing.T) string {
	t.Helper()
	goTool, err := exec.LookPath("go")
	if err != nil {
		t.Skipf("no go tool on PATH to build the command with: %v", err)
	}
	name := "datagen"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	binary := filepath.Join(t.TempDir(), name)
	if out, err := exec.Command(goTool, "build", "-o", binary, ".").CombinedOutput(); err != nil {
		t.Fatalf("go build: %v\n%s", err, out)
	}
	return binary
}

// stallingServer answers the first requests and then holds every later one open, until it is healed.
type stallingServer struct {
	*httptest.Server
	answers int // how many requests are answered before the stall

	mu       sync.Mutex
	healed   bool
	asked    []int // the seed of every request, in arrival order
	answered []int // the seeds that got a reply

	sent    chan struct{} // closed once the last reply before the stall is on its way
	release chan struct{} // closed when the test ends, so no held request outlives it
}

func newStallingServer(t *testing.T, answers int) *stallingServer {
	t.Helper()
	s := &stallingServer{answers: answers, sent: make(chan struct{}), release: make(chan struct{})}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var request struct {
			Seed int `json:"seed"`
		}
		json.Unmarshal(body, &request)
		s.mu.Lock()
		s.asked = append(s.asked, request.Seed)
		hold := !s.healed && len(s.answered) >= s.answers
		if !hold {
			s.answered = append(s.answered, request.Seed)
		}
		last := !s.healed && len(s.answered) == s.answers
		s.mu.Unlock()
		if hold {
			select {
			case <-r.Context().Done():
			case <-s.release:
			}
			return
		}
		json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"message":       map[string]any{"content": fmt.Sprintf(`{"title":"Job %d"}`, request.Seed)},
				"finish_reason": "stop",
			}},
		})
		if last {
			w.(http.Flusher).Flush()
			close(s.sent)
		}
	}))
	t.Cleanup(s.Close)
	// Registered last, so it runs first: Close waits for the held requests.
	t.Cleanup(func() { close(s.release) })
	return s
}

func (s *stallingServer) heal() (askedSoFar int, answered []int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.healed = true
	return len(s.asked), append([]int(nil), s.answered...)
}

func (s *stallingServer) askedSince(n int) []int {
	s.mu.Lock()
	defer s.mu.Unlock()
	seeds := append([]int(nil), s.asked[n:]...)
	sort.Ints(seeds)
	return seeds
}

func cacheEntries(t *testing.T, cache string) []string {
	t.Helper()
	entries, err := filepath.Glob(filepath.Join(cache, "*", "*.json"))
	if err != nil {
		t.Fatal(err)
	}
	return entries
}

func TestKilledProcessFinishesOnRestartWithoutAskingAgain(t *testing.T) {
	binary := buildCommand(t)
	const records, answers = 6, 3
	srv := newStallingServer(t, answers)
	dir := t.TempDir()
	recipe := filepath.Join(dir, "postings.json")
	out := filepath.Join(dir, "out")
	cache := filepath.Join(dir, "cache")
	writeRecipeOf(t, recipe, srv.URL, "record", records)
	args := []string{"run", recipe, "-o", out, "--cache", cache, "--parallel", "2"}

	// The first process gets three replies and then waits for requests the server never answers.
	var firstOutput bytes.Buffer
	first := exec.Command(binary, args...)
	first.Stdout, first.Stderr = &firstOutput, &firstOutput
	if err := first.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan error, 1)
	go func() { exited <- first.Wait() }()
	killed := false
	t.Cleanup(func() {
		if !killed {
			first.Process.Kill()
			<-exited
		}
	})
	select {
	case <-srv.sent:
	case err := <-exited:
		killed = true
		t.Fatalf("the process ended by itself before the server stalled: %v\n%s", err, firstOutput.String())
	case <-time.After(60 * time.Second):
		t.Fatal("the server never sent its replies")
	}
	// The replies are on their way; the kill waits until the process has stored each of them.
	for deadline := time.Now().Add(60 * time.Second); len(cacheEntries(t, cache)) < answers; {
		if time.Now().After(deadline) {
			t.Fatalf("%d cache entries, want %d: the replies sent were never stored", len(cacheEntries(t, cache)), answers)
		}
		time.Sleep(5 * time.Millisecond)
	}
	if err := first.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	killed = true
	if err := <-exited; err == nil {
		t.Fatalf("the process was not killed, it ended with success:\n%s", firstOutput.String())
	}
	if got := len(cacheEntries(t, cache)); got != answers {
		t.Errorf("%d cache entries after the kill, want %d", got, answers)
	}
	for _, name := range []string{"data.jsonl", "rejects.jsonl", "manifest.json"} {
		if _, err := os.Stat(filepath.Join(out, name)); !os.IsNotExist(err) {
			t.Errorf("the killed process left %s (%v)", name, err)
		}
	}

	// The second process meets a healthy server.
	askedBefore, answered := srv.heal()
	if len(answered) != answers {
		t.Fatalf("the server answered %v, want %d requests", answered, answers)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	var stdout, stderr bytes.Buffer
	second := exec.CommandContext(ctx, binary, args...)
	second.Stdout, second.Stderr = &stdout, &stderr
	if err := second.Run(); err != nil {
		t.Fatalf("the restart: %v\nstdout: %s\nstderr: %s", err, stdout.String(), stderr.String())
	}
	if got, want := stdout.String(), "6 records, 6 accepted, 0 rejected, 3 model calls, 3 cache hits\n"; got != want || stderr.Len() != 0 {
		t.Errorf("the restart printed %q and %q, want %q and nothing", got, stderr.String(), want)
	}

	// Asked after the restart: every seed of the recipe except the ones answered before the kill.
	wasAnswered := map[int]bool{}
	for _, seed := range answered {
		wasAnswered[seed] = true
	}
	var missing []int
	for seed := 10; seed < 10+records; seed++ {
		if !wasAnswered[seed] {
			missing = append(missing, seed)
		}
	}
	if got := srv.askedSince(askedBefore); !reflect.DeepEqual(got, missing) {
		t.Errorf("the restart asked for seeds %v, want %v: the ones not among the answered %v", got, missing, answered)
	}

	// The dataset is complete: all six records, and the manifest's hashes are those of the two files.
	wantData := `{"title":"Job 10"}
{"title":"Job 11"}
{"title":"Job 12"}
{"title":"Job 13"}
{"title":"Job 14"}
{"title":"Job 15"}
`
	files := map[string]string{}
	for _, name := range []string{"data.jsonl", "rejects.jsonl", "manifest.json"} {
		data, err := os.ReadFile(filepath.Join(out, name))
		if err != nil {
			t.Fatal(err)
		}
		files[name] = string(data)
	}
	if files["data.jsonl"] != wantData || files["rejects.jsonl"] != "" {
		t.Errorf("data.jsonl = %q, rejects.jsonl = %q", files["data.jsonl"], files["rejects.jsonl"])
	}
	var manifest struct {
		Files map[string]struct {
			SHA256 string `json:"sha256"`
		} `json:"files"`
	}
	if err := json.Unmarshal([]byte(files["manifest.json"]), &manifest); err != nil {
		t.Fatal(err)
	}
	// The SHA-256 of wantData and of no bytes, computed with sha256sum.
	for name, want := range map[string]string{
		"data.jsonl":    "e0d14a97268b857987a7cdc82cf368abc3502276b05a408a0408a486fd09e4c1",
		"rejects.jsonl": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
	} {
		sum := sha256.Sum256([]byte(files[name]))
		if got := manifest.Files[name].SHA256; got != want || got != hex.EncodeToString(sum[:]) {
			t.Errorf("the manifest says %s has SHA-256 %q; want %s, and the file has %s", name, got, want, hex.EncodeToString(sum[:]))
		}
	}
}
