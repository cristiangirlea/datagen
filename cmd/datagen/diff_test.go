package main

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/runner"
)

func TestDiffArgumentErrors(t *testing.T) {
	const two = "expected two dataset directories, the old one first"
	for _, tc := range []struct {
		name    string
		args    []string
		problem string
	}{
		{"no directory", []string{"diff"}, two},
		{"one directory", []string{"diff", "a"}, two},
		{"three directories", []string{"diff", "a", "b", "c"}, two},
		{"an empty directory", []string{"diff", "", "b"}, two},
		{"an empty output", []string{"diff", "a", "b", "-o", ""}, "-o must not be empty"},
		{"an unknown flag", []string{"diff", "a", "b", "--cache", "c"}, "flag provided but not defined: -cache"},
	} {
		code, stdout, stderr := invoke(tc.args...)
		if want := "datagen: " + tc.problem + "\n" + usageLine; code != 2 || stdout != "" || stderr != want {
			t.Errorf("%s: exit %d, stdout %q, stderr %q; want exit 2 and stderr %q", tc.name, code, stdout, stderr, want)
		}
	}
	if code, stdout, stderr := invoke("diff", "-h"); code != 0 || stdout != usageLine || stderr != "" {
		t.Errorf("diff -h: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
}

func TestDiffOfTwoRuns(t *testing.T) {
	srv, count := modelServer(t)
	dir := t.TempDir()
	cache := filepath.Join(dir, "cache")
	older, newer := filepath.Join(dir, "night 1"), filepath.Join(dir, "night 2")
	// The same recipe but for one more record: seeds 10 and 11 are accepted, 12 is rejected, 13 is new.
	for n, out := range []string{older, newer} {
		recipe := filepath.Join(dir, filepath.Base(out)+".json")
		writeRecipeOf(t, recipe, srv.URL, "record", 3+n)
		if code, _, stderr := invoke("run", recipe, "-o", out, "--cache", cache); code != 0 {
			t.Fatalf("run %d: exit %d, stderr %q", n, code, stderr)
		}
	}
	requests := count.Load()

	code, stdout, stderr := invoke("diff", older, newer)
	if code != 0 || stderr != "" {
		t.Fatalf("exit %d, stderr %q", code, stderr)
	}
	var report runner.DiffReport
	if err := json.Unmarshal([]byte(stdout), &report); err != nil {
		t.Fatal(err)
	}
	if report.Accepted != (runner.AcceptedDiff{Added: 1, Unchanged: 2}) || report.Identical ||
		len(report.RecipeDiffers) != 1 || report.RecipeDiffers[0] != "recipe.sha256" || len(report.ProvenanceDiffers) != 0 {
		t.Errorf("report %+v", report)
	}
	if strings.Contains(stdout, "Job") {
		t.Errorf("the report holds a record's text: %s", stdout)
	}
	if count.Load() != requests {
		t.Error("diff called the model")
	}

	// Into a file: the same bytes, and one line on the console.
	out := filepath.Join(dir, "diff.json")
	code, line, stderr := invoke("diff", "-o", out, older, newer)
	if code != 0 || stderr != "" || line != "diff: 1 added, 0 removed, 0 changed, 2 unchanged\n" {
		t.Errorf("-o: exit %d, stdout %q, stderr %q", code, line, stderr)
	}
	if text, err := os.ReadFile(out); err != nil || string(text) != stdout {
		t.Errorf("-o wrote %q (%v), want what stdout has", text, err)
	}

	var errs bytes.Buffer
	if code := run(t.Context(), []string{"diff", older, newer}, failingWriter{}, &errs); code != 1 || errs.String() != "datagen: writing the report: the disk is full\n" {
		t.Errorf("an unwritable report: exit %d, stderr %q", code, errs.String())
	}

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	var printed bytes.Buffer
	errs.Reset()
	if code := run(ctx, []string{"diff", older, newer}, &printed, &errs); code != 1 || printed.Len() != 0 || errs.String() != "datagen: interrupted; no file was written\n" {
		t.Errorf("an interrupt: exit %d, stdout %q, stderr %q", code, printed.String(), errs.String())
	}

	// A dataset that is no longer whole: one line on stderr, nothing on stdout.
	if err := os.Remove(filepath.Join(newer, "data.jsonl")); err != nil {
		t.Fatal(err)
	}
	code, stdout, stderr = invoke("diff", older, newer)
	if code != 1 || stdout != "" || stderr != "datagen: new dataset: the dataset is incomplete: run its recipe again to finish it\n" {
		t.Errorf("an incomplete dataset: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
}
