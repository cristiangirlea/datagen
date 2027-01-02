package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/cristiangirlea/datagen/internal/rootfile"
)

func TestNightlyDryRun(t *testing.T) {
	srv, count := modelServer(t)
	root := t.TempDir()
	first, second := filepath.Join(root, "first.json"), filepath.Join(root, "second.json")
	writeRecipeOf(t, first, srv.URL, "record", 3)
	writeRecipeOf(t, second, srv.URL, "record", 4)
	night := func(date string) string { return filepath.Join(root, "postings", date) }
	runNight := func(recipe, date string) (int, string, string) {
		return invoke("nightly", recipe, "--root", root, "--date", date, "--parallel", "2")
	}
	read := func(p string) []byte {
		t.Helper()
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	write := func(p string, b []byte) {
		t.Helper()
		if err := os.WriteFile(p, b, 0644); err != nil {
			t.Fatal(err)
		}
	}
	remove := func(p string) {
		t.Helper()
		if err := os.Remove(p); err != nil {
			t.Fatal(err)
		}
	}
	noReport := func(date string) {
		t.Helper()
		if _, err := os.Stat(filepath.Join(night(date), "diff.json")); !os.IsNotExist(err) {
			t.Fatalf("night %s report: %v", date, err)
		}
	}
	ok := func(recipe, date string) {
		t.Helper()
		if code, _, err := runNight(recipe, date); code != 0 {
			t.Fatalf("night %s: %d %s", date, code, err)
		}
	}
	bad := func(recipe, date, part string) {
		t.Helper()
		if code, stdout, err := runNight(recipe, date); code != 1 || stdout != "" || !strings.Contains(err, part) {
			t.Fatalf("night %s: %d stdout=%q err=%q", date, code, stdout, err)
		}
	}
	ok(first, "2026-01-01")
	noReport("2026-01-01")
	if count.Load() != 3 {
		t.Fatalf("first: %d calls", count.Load())
	}
	// A directory with no manifest is skipped; a future date is not a candidate.
	for _, date := range []string{"2026-01-02", "2026-12-31"} {
		if err := os.MkdirAll(filepath.Join(night(date), "dataset"), 0755); err != nil {
			t.Fatal(err)
		}
	}
	ok(second, "2026-01-03")
	if count.Load() != 7 {
		t.Fatalf("per-night cache not independent: %d calls", count.Load())
	}
	reportPath := filepath.Join(night("2026-01-03"), "diff.json")
	report := read(reportPath)
	if !strings.Contains(string(report), "\"added\": 1") || !strings.Contains(string(report), "recipe.sha256") {
		t.Fatalf("report=%s", report)
	}
	code, expected, err := invoke("diff", filepath.Join(night("2026-01-01"), "dataset"), filepath.Join(night("2026-01-03"), "dataset"))
	if code != 0 || err != "" || expected != string(report) {
		t.Fatalf("independent diff: %d %q", code, err)
	}
	before, errStat := os.Stat(reportPath)
	if errStat != nil {
		t.Fatal(errStat)
	}
	ok(second, "2026-01-03")
	after, errStat := os.Stat(reportPath)
	if errStat != nil {
		t.Fatal(errStat)
	}
	if count.Load() != 7 || !os.SameFile(before, after) || !before.ModTime().Equal(after.ModTime()) || string(read(reportPath)) != string(report) {
		t.Fatal("retry changed report or made a model call")
	}
	write(reportPath, []byte("invalid"))
	bad(second, "2026-01-03", "existing nightly report does not match")
	if string(read(reportPath)) != "invalid" {
		t.Fatal("invalid report overwritten")
	}
	write(reportPath, report)
	// Manifest-present but incomplete latest previous night cannot be skipped.
	partial := filepath.Join(night("2026-01-03"), "dataset", "data.jsonl")
	remove(partial)
	bad(second, "2026-01-04", "previous night 2026-01-03")
	noReport("2026-01-04")
	if _, err := os.Stat(night("2026-01-04")); !os.IsNotExist(err) || count.Load() != 7 {
		t.Fatalf("invalid previous night led to current output or model calls: %v", err)
	}
	ok(second, "2026-01-03") // resume from this night's cache
	ok(second, "2026-01-04") // retry against restored previous dataset
	if count.Load() != 11 {
		t.Fatalf("retries made additional calls: %d", count.Load())
	}
	// Complete but corrupted previous candidate also fails closed.
	broken := filepath.Join(night("2026-01-04"), "dataset", "data.jsonl")
	write(broken, []byte("changed\n"))
	bad(second, "2026-01-05", "previous night 2026-01-04")
	noReport("2026-01-05")
	if _, err := os.Stat(night("2026-01-05")); !os.IsNotExist(err) || count.Load() != 11 {
		t.Fatalf("corrupted previous night led to current output or model calls: %v", err)
	}
}

func TestNightlyRefusesInvalidDateAndWorkers(t *testing.T) {
	for _, args := range [][]string{
		{"nightly", "recipe", "--root", "root"},
		{"nightly", "recipe", "--root", "root", "--date", "2026-02-30"},
		{"nightly", "recipe", "--root", "root", "--date", "../2026-01-01"},
		{"nightly", "recipe", "--root", "root", "--date", "2026-01-01", "--parallel", "5"},
		{"nightly", "recipe", "--root", "root", "--date", "2026-01-01", "--parallel", "0"},
	} {
		if code, _, _ := invoke(args...); code != 2 {
			t.Fatalf("args %v: %d", args, code)
		}
	}
}

func TestNightlyRefusesDirectoryAlias(t *testing.T) {
	srv, count := modelServer(t)
	root, outside := t.TempDir(), t.TempDir()
	rec := filepath.Join(root, "recipe.json")
	writeRecipe(t, rec, srv.URL, "record")
	if err := os.Symlink(outside, filepath.Join(root, "postings")); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	if code, _, _ := invoke("nightly", rec, "--root", root, "--date", "2026-01-01"); code != 1 {
		t.Fatalf("alias accepted: %d", code)
	}
	if entries, err := os.ReadDir(outside); err != nil || len(entries) != 0 || count.Load() != 0 {
		t.Fatalf("outside modified or model called")
	}
}

func TestNightlyRefusesSeedChangeAndOrphanReport(t *testing.T) {
	srv, count := modelServer(t)
	root := t.TempDir()
	rec := filepath.Join(root, "recipe.json")
	writeRecipe(t, rec, srv.URL, "record")
	runDay := func(date string) (int, string, string) { return invoke("nightly", rec, "--root", root, "--date", date) }
	if code, _, err := runDay("2026-01-01"); code != 0 {
		t.Fatal(err)
	}
	orphan := filepath.Join(root, "postings", "2026-01-01", "diff.json")
	if err := os.WriteFile(orphan, []byte("orphan"), 0644); err != nil {
		t.Fatal(err)
	}
	if code, _, err := runDay("2026-01-01"); code != 1 || !strings.Contains(err, "no previous night") {
		t.Fatalf("orphan: %d %q", code, err)
	}
	if err := os.Remove(orphan); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(rec)
	if err != nil {
		t.Fatal(err)
	}
	changed := strings.Replace(string(raw), "\"seed\": 10", "\"seed\": 20", 1)
	if changed == string(raw) {
		t.Fatal("seed fixture not changed")
	}
	if err := os.WriteFile(rec, []byte(changed), 0644); err != nil {
		t.Fatal(err)
	}
	if code, _, err := runDay("2026-01-02"); code != 1 || !strings.Contains(err, "seed differs") {
		t.Fatalf("seed change: %d %q", code, err)
	}
	if _, err := os.Stat(filepath.Join(root, "postings", "2026-01-02")); !os.IsNotExist(err) || count.Load() != 3 {
		t.Fatalf("seed mismatch produced output or called the model: %v", err)
	}
	if err := os.WriteFile(rec, raw, 0644); err != nil {
		t.Fatal(err)
	}
	if code, _, err := runDay("2026-01-02"); code != 0 || count.Load() != 6 {
		t.Fatalf("corrected seed retry: %d %q calls=%d", code, err, count.Load())
	}
}

func TestNightlyCommittedReportRetry(t *testing.T) {
	srv, count := modelServer(t)
	root := t.TempDir()
	rec := filepath.Join(root, "recipe.json")
	writeRecipe(t, rec, srv.URL, "record")
	runDay := func(date string) (int, string, string) { return invoke("nightly", rec, "--root", root, "--date", date) }
	if code, _, err := runDay("2026-01-01"); code != 0 {
		t.Fatal(err)
	}
	real := rootfile.Link
	t.Cleanup(func() { rootfile.Link = real })
	rootfile.Link = func(root *os.Root, from, to string) error {
		if err := real(root, from, to); err != nil {
			return err
		}
		if to == "diff.json" {
			return root.Remove(from)
		}
		return nil
	}
	if code, _, err := runDay("2026-01-02"); code != 1 || !strings.Contains(err, "output is written") {
		t.Fatalf("post-link cleanup: %d %q", code, err)
	}
	rootfile.Link = real
	p := filepath.Join(root, "postings", "2026-01-02", "diff.json")
	before, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	if code, _, err := runDay("2026-01-02"); code != 0 {
		t.Fatalf("retry: %d %q", code, err)
	}
	after, err := os.Stat(p)
	if err != nil || !os.SameFile(before, after) || !before.ModTime().Equal(after.ModTime()) || count.Load() != 6 {
		t.Fatalf("retry replaced report or called model: %v", err)
	}
}

func TestNightlyRefusesWrongKindAndNameBeforeGeneration(t *testing.T) {
	srv, count := modelServer(t)
	root := t.TempDir()
	rec := filepath.Join(root, "recipe.json")
	writeRecipe(t, rec, srv.URL, "record")
	runDay := func(date string) (int, string, string) { return invoke("nightly", rec, "--root", root, "--date", date) }
	if code, _, err := runDay("2026-01-01"); code != 0 {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(rec)
	if err != nil {
		t.Fatal(err)
	}
	task := fmt.Sprintf("{\"kind\":\"task\",\"name\":\"postings\",\"endpoint\":\"%s/v1\",\"model\":{\"id\":\"m\",\"file_sha256\":\"%s\"},\"sampling\":{\"max_tokens\":40},\"seed\":10,\"prompt\":\"Describe {{requirement}}\",\"tasks\":[{\"id\":\"one\",\"requirement\":\"Invent a story\",\"gate\":[\"check one\"]}]}", srv.URL, strings.Repeat("a", 64))
	if err := os.WriteFile(rec, []byte(task), 0644); err != nil {
		t.Fatal(err)
	}
	// Confirm it is a valid task recipe, rather than a parser error.
	if code, _, err := runDay("2026-01-02"); code != 1 || !strings.Contains(err, "kind or seed differs") {
		t.Fatalf("wrong kind: %d %q", code, err)
	}
	if _, err := os.Stat(filepath.Join(root, "postings", "2026-01-02")); !os.IsNotExist(err) || count.Load() != 3 {
		t.Fatalf("wrong kind wrote output or called model: %v", err)
	}
	if err := os.WriteFile(rec, raw, 0644); err != nil {
		t.Fatal(err)
	}
	manifest := filepath.Join(root, "postings", "2026-01-01", "dataset", "manifest.json")
	prior, err := os.ReadFile(manifest)
	if err != nil {
		t.Fatal(err)
	}
	nameChanged := strings.Replace(string(prior), "\"name\": \"postings\"", "\"name\": \"other\"", 1)
	if nameChanged == string(prior) {
		t.Fatal("name fixture unchanged")
	}
	if err := os.WriteFile(manifest, []byte(nameChanged), 0644); err != nil {
		t.Fatal(err)
	}
	if code, _, err := runDay("2026-01-02"); code != 1 || !strings.Contains(err, "name, kind or seed differs") {
		t.Fatalf("wrong name: %d %q", code, err)
	}
	if _, err := os.Stat(filepath.Join(root, "postings", "2026-01-02")); !os.IsNotExist(err) || count.Load() != 3 {
		t.Fatalf("wrong name wrote output or called model: %v", err)
	}
	if err := os.WriteFile(manifest, prior, 0644); err != nil {
		t.Fatal(err)
	}
	if code, _, err := runDay("2026-01-02"); code != 0 || count.Load() != 6 {
		t.Fatalf("corrected retry: %d %q calls=%d", code, err, count.Load())
	}
}

func TestNightlyCanceledAndExternalEndpointNoEffects(t *testing.T) {
	srv, count := modelServer(t)
	root := t.TempDir()
	rec := filepath.Join(root, "recipe.json")
	writeRecipe(t, rec, srv.URL, "record")
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	var stdout, stderr bytes.Buffer
	args := []string{"nightly", rec, "--root", root, "--date", "2026-01-01"}
	if code := run(ctx, args, &stdout, &stderr); code != 1 || stdout.Len() != 0 || !strings.Contains(stderr.String(), "context canceled") {
		t.Fatalf("canceled: %d %q", code, stderr.String())
	}
	if entries, err := os.ReadDir(root); err != nil || len(entries) != 1 || count.Load() != 0 {
		t.Fatalf("canceled changed root or called model: %v", err)
	}
	// An off-host endpoint must be refused before any network call. The domain
	// is deliberately invalid and this test never resolves or contacts it.
	writeRecipe(t, rec, "https://example.invalid", "record")
	if code, _, err := invoke(args...); code != 1 || !strings.Contains(err, "endpoint must name loopback") {
		t.Fatalf("external endpoint: %d %q", code, err)
	}
	if entries, err := os.ReadDir(root); err != nil || len(entries) != 1 || count.Load() != 0 {
		t.Fatalf("external endpoint changed root or called model: %v", err)
	}
}

func TestNightlyRefusesARedactionRecipeBeforeAnyEffect(t *testing.T) {
	srv, count := modelServer(t)
	root := t.TempDir()
	rec := filepath.Join(root, "recipe.json")
	writeRecipe(t, rec, srv.URL, "record")
	raw, err := os.ReadFile(rec)
	if err != nil {
		t.Fatal(err)
	}
	// There is no redaction configuration: under either name the member is one the typed recipe does not have.
	for _, tc := range []struct{ field, member string }{
		{"redaction", `"redaction": true`},
		{"redaction", `"redaction": false`},
		{"redaction", `"redaction": null`},
		{"redaction", `"redaction": {"endpoint": "http://127.0.0.1:9/v1"}`},
		{"redaction", `"bridge": {"endpoint": "http://127.0.0.1:9/v1", "redaction": true}`},
		{"redact", `"redact": true`},
		{"redact", `"redact": null`},
		{"redact", `"redact": {"endpoint": "http://127.0.0.1:9/v1"}`},
		{"redact", `"bridge": {"endpoint": "http://127.0.0.1:9/v1", "redact": true}`},
	} {
		member := tc.member
		text := strings.Replace(string(raw), `"seed": 10,`, `"seed": 10, `+member+`,`, 1)
		if text == string(raw) {
			t.Fatal("recipe fixture unchanged")
		}
		if err := os.WriteFile(rec, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		code, stdout, stderr := invoke("nightly", rec, "--root", root, "--date", "2026-01-01")
		if code != 1 || stdout != "" || !strings.Contains(stderr, `unknown field "`+tc.field+`"`) {
			t.Errorf("%s: exit %d, stdout %q, stderr %q", member, code, stdout, stderr)
		}
		if entries, err := os.ReadDir(root); err != nil || len(entries) != 1 || count.Load() != 0 {
			t.Errorf("%s: the root holds %d entries (%v) after %d model calls", member, len(entries), err, count.Load())
		}
	}
}

// A schema describes the records: its property names are the author's and configure nothing.
func TestNightlyAllowsSchemaPropertiesNamedRedaction(t *testing.T) {
	root := t.TempDir()
	rec := filepath.Join(root, "recipe.json")
	// No records, so no request: nothing listens at this address and nothing asks it.
	writeRecipeOf(t, rec, "http://127.0.0.1:9", "record", 0)
	raw, err := os.ReadFile(rec)
	if err != nil {
		t.Fatal(err)
	}
	const properties = `"properties": {`
	text := strings.Replace(string(raw), properties, properties+`"redaction": {"type": "object", "properties": {"redact": {"type": "boolean"}}}, "redact": {"type": "string"}, `, 1)
	if text == string(raw) {
		t.Fatal("recipe fixture unchanged")
	}
	if err := os.WriteFile(rec, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	// The second night also holds the first one's manifest to the checks.
	for _, tc := range []struct{ date, compared string }{
		{"2026-01-01", ""},
		{"2026-01-02", "compared with 2026-01-01\n"},
	} {
		code, stdout, stderr := invoke("nightly", rec, "--root", root, "--date", tc.date)
		if want := "nightly " + tc.date + ": 0 kept, 0 rejected, 0 model calls, 0 cache hits\n" + tc.compared; code != 0 || stderr != "" || stdout != want {
			t.Fatalf("exit %d, stdout %q, stderr %q; want stdout %q", code, stdout, stderr, want)
		}
	}
}

func TestNightlyRefusesARedactedManifestBeforeGeneration(t *testing.T) {
	srv, count := modelServer(t)
	root := t.TempDir()
	rec := filepath.Join(root, "recipe.json")
	writeRecipe(t, rec, srv.URL, "record")
	runDay := func(date string) (int, string, string) { return invoke("nightly", rec, "--root", root, "--date", date) }
	if code, _, stderr := runDay("2026-01-01"); code != 0 {
		t.Fatal(stderr)
	}
	manifest := filepath.Join(root, "postings", "2026-01-01", "dataset", "manifest.json")
	prior, err := os.ReadFile(manifest)
	if err != nil {
		t.Fatal(err)
	}
	next := filepath.Join(root, "postings", "2026-01-02")
	const lastFilter = "\n    }\n  ],\n  \"files\""
	for _, tc := range []struct{ name, old, replacement, want string }{
		{"a redaction member", "\n  \"counts\": {", "\n  \"redaction\": {\n    \"model\": \"r\"\n  },\n  \"counts\": {", "manifest.json is not a datagen manifest"},
		{"a redact member", "\n  \"counts\": {", "\n  \"redact\": {\n    \"model\": \"r\"\n  },\n  \"counts\": {", "manifest.json is not a datagen manifest"},
		// Every member of this one is known: only the filter's name tells.
		{"a redact filter", lastFilter, "\n    },\n    {\n      \"name\": \"redact\",\n      \"checked\": 2,\n      \"rejected\": 0,\n      \"acceptance_rate\": 1" + lastFilter, "ran a filter that nightly generation does not, such as redaction"},
	} {
		text := strings.Replace(string(prior), tc.old, tc.replacement, 1)
		if text == string(prior) {
			t.Fatalf("%s: manifest fixture unchanged:\n%s", tc.name, prior)
		}
		if err := os.WriteFile(manifest, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		code, stdout, stderr := runDay("2026-01-02")
		if code != 1 || stdout != "" || !strings.Contains(stderr, "previous night 2026-01-01: ") || !strings.Contains(stderr, tc.want) {
			t.Errorf("%s: exit %d, stdout %q, stderr %q", tc.name, code, stdout, stderr)
		}
		if _, err := os.Stat(next); !os.IsNotExist(err) || count.Load() != 3 {
			t.Errorf("%s: output (%v) or a model call (%d in total)", tc.name, err, count.Load())
		}
		if got, err := os.ReadFile(manifest); err != nil || string(got) != text {
			t.Errorf("%s: the previous manifest was changed (%v)", tc.name, err)
		}
	}

	// As it was written, the same night is accepted.
	if err := os.WriteFile(manifest, prior, 0o644); err != nil {
		t.Fatal(err)
	}
	if code, _, stderr := runDay("2026-01-02"); code != 0 || count.Load() != 6 {
		t.Fatalf("restored: exit %d, stderr %q, %d calls", code, stderr, count.Load())
	}
}

// nightFiles is every file of a night but its cache, by its path in it.
func nightFiles(t *testing.T, night string) map[string]string {
	t.Helper()
	found := map[string]string{}
	for _, name := range []string{"dataset/data.jsonl", "dataset/rejects.jsonl", "dataset/manifest.json", "diff.json"} {
		text, err := os.ReadFile(filepath.Join(night, name))
		if err == nil {
			found[name] = string(text)
		} else if !os.IsNotExist(err) {
			t.Fatal(err)
		}
	}
	return found
}

func TestNightlyGoesOnAfterAnInterruptedGeneration(t *testing.T) {
	srv, count := modelServer(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var asked atomic.Int64
	front := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// The third request is the one that is under way when the run is stopped.
		if asked.Add(1) == 3 {
			// The server sees that the client is gone only once the body is read.
			io.Copy(io.Discard, r.Body)
			cancel()
			<-r.Context().Done()
			return
		}
		srv.Config.Handler.ServeHTTP(w, r)
	}))
	t.Cleanup(front.Close)
	root := t.TempDir()
	rec := filepath.Join(root, "recipe.json")
	writeRecipe(t, rec, front.URL, "record")
	args := func(date string) []string {
		return []string{"nightly", rec, "--root", root, "--date", date, "--parallel", "1"}
	}
	var stdout, stderr bytes.Buffer
	if code := run(ctx, args("2026-01-01"), &stdout, &stderr); code != 1 || stdout.Len() != 0 {
		t.Fatalf("interrupted: exit %d, stdout %q, stderr %q", code, stdout.String(), stderr.String())
	}
	if got := nightFiles(t, filepath.Join(root, "postings", "2026-01-01")); len(got) != 0 || count.Load() != 2 {
		t.Fatalf("interrupted: files %v after %d replies", got, count.Load())
	}
	if code, out, err := invoke(args("2026-01-01")...); code != 0 || out != "nightly 2026-01-01: 2 kept, 1 rejected, 1 model calls, 2 cache hits\n" {
		t.Fatalf("retry: exit %d, stdout %q, stderr %q", code, out, err)
	}
}

func TestNightlyRetryFinishesAPublicationStoppedAtAnyFile(t *testing.T) {
	srv, count := modelServer(t)
	root := t.TempDir()
	rec := filepath.Join(root, "recipe.json")
	writeRecipe(t, rec, srv.URL, "record")
	runDay := func(date string) (int, string, string) { return invoke("nightly", rec, "--root", root, "--date", date) }
	if code, _, err := runDay("2026-01-01"); code != 0 {
		t.Fatal(err)
	}
	real := rootfile.Link
	t.Cleanup(func() { rootfile.Link = real })
	// In the order they are published.
	for n, stopped := range []string{"manifest.json", "data.jsonl", "rejects.jsonl", "diff.json"} {
		date := fmt.Sprintf("2026-01-%02d", n+2)
		night := filepath.Join(root, "postings", date)
		rootfile.Link = func(root *os.Root, from, to string) error {
			if to == stopped {
				return errors.New("stopped here")
			}
			return real(root, from, to)
		}
		if code, _, err := runDay(date); code != 1 || !strings.Contains(err, "stopped here") {
			t.Fatalf("%s: exit %d, stderr %q", stopped, code, err)
		}
		rootfile.Link = real
		left, calls := nightFiles(t, night), count.Load()
		if len(left) != n {
			t.Errorf("stopped at %s the night holds %d files, want %d", stopped, len(left), n)
		}
		if code, _, err := runDay(date); code != 0 || count.Load() != calls {
			t.Fatalf("%s: retry: exit %d, %d more calls, stderr %q", stopped, code, count.Load()-calls, err)
		}
		whole := nightFiles(t, night)
		if len(whole) != 4 {
			t.Errorf("%s: after the retry the night holds %d files", stopped, len(whole))
		}
		for name, text := range left {
			if whole[name] != text {
				t.Errorf("%s: the retry changed %s", stopped, name)
			}
		}
	}
}

func TestNightlyRootGoesWhereTheSystemTakesItsPath(t *testing.T) {
	srv, _ := modelServer(t)
	storage, beside := t.TempDir(), t.TempDir()
	rec := filepath.Join(t.TempDir(), "recipe.json")
	writeRecipe(t, rec, srv.URL, "record")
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
	// Windows cleans a path before it follows a link.
	reached, other := storage, beside
	if runtime.GOOS == "windows" {
		reached, other = beside, storage
	}
	if code, _, err := invoke("nightly", rec, "--root", beside+"/link/..", "--date", "2026-01-01"); code != 0 {
		t.Fatal(err)
	}
	if got := nightFiles(t, filepath.Join(reached, "postings", "2026-01-01")); len(got) != 3 {
		t.Errorf("the folder the path leads to has %d files of the night, want 3", len(got))
	}
	// Only what the test put there.
	if got, err := os.ReadDir(other); err != nil || len(got) != 1 {
		t.Errorf("the other folder holds %v (%v)", got, err)
	}
}

func TestNightlyRefusesASeriesOfAnotherSpelling(t *testing.T) {
	srv, count := modelServer(t)
	root := t.TempDir()
	rec := filepath.Join(root, "recipe.json")
	writeRecipe(t, rec, srv.URL, "record")
	if code, _, err := invoke("nightly", rec, "--root", root, "--date", "2026-01-01"); code != 0 {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(root, "POSTINGS")); err != nil {
		t.Skip("this file system tells upper and lower case apart")
	}
	text, err := os.ReadFile(rec)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(rec, bytes.Replace(text, []byte(`"postings"`), []byte(`"Postings"`), 1), 0o644); err != nil {
		t.Fatal(err)
	}
	if code, _, err := invoke("nightly", rec, "--root", root, "--date", "2026-01-02"); code != 1 || !strings.Contains(err, "name, kind or seed differs") || count.Load() != 3 {
		t.Errorf("exit %d, stderr %q after %d calls", code, err, count.Load())
	}
}
