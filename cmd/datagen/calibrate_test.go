package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/cristiangirlea/datagen/internal/runner"
)

func TestCalibrateArgumentErrors(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
		want string
	}{
		{"no recipe", []string{"calibrate", "--in", "d", "--labels", "l"}, "datagen: expected one recipe file\n" + usageLine},
		{"no input directory", []string{"calibrate", "a.json", "--labels", "l"}, "datagen: --in <dir> is required\n" + usageLine},
		{"no labels", []string{"calibrate", "a.json", "--in", "d"}, "datagen: --labels <file> is required\n" + usageLine},
		{"an empty judged directory", []string{"calibrate", "a.json", "--in", "d", "--labels", "l", "--judged="}, "datagen: --judged must not be empty\n" + usageLine},
		{"an output directory", []string{"calibrate", "a.json", "--in", "d", "--labels", "l", "-o", "x"}, "datagen: flag provided but not defined: -o\n" + usageLine},
	} {
		t.Run(tc.name, func(t *testing.T) {
			code, stdout, stderr := invoke(tc.args...)
			if code != 2 || stdout != "" || stderr != tc.want {
				t.Errorf("exit %d, stdout %q, stderr %q; want exit 2 and stderr %q", code, stdout, stderr, tc.want)
			}
		})
	}
}

func TestCalibrateAQARecipe(t *testing.T) {
	srv := newQAServer(t)
	dir := t.TempDir()
	recipe := writeQARecipe(t, dir, srv.URL)
	out, judged, cache := filepath.Join(dir, "out"), filepath.Join(dir, "judged"), filepath.Join(dir, "cache")
	if code, _, stderr := invoke("run", recipe, "-o", out, "--cache", cache); code != 0 {
		t.Fatalf("run: %s", stderr)
	}
	// The judge supports no answer: it keeps the two unanswerable records and rejects the two answerable ones.
	if code, _, stderr := invoke("judge", recipe, "--in", out, "-o", judged, "--cache", cache); code != 0 {
		t.Fatalf("judge: %s", stderr)
	}
	data, err := os.ReadFile(filepath.Join(out, "data.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	// One answerable record is labelled not grounded, the other grounded.
	var labels strings.Builder
	bad := false
	for line := range strings.SplitSeq(strings.TrimSuffix(string(data), "\n"), "\n") {
		var record struct {
			Index      int  `json:"index"`
			Answerable bool `json:"answerable"`
		}
		if err := json.Unmarshal([]byte(line), &record); err != nil {
			t.Fatal(err)
		}
		grounded := !record.Answerable || bad
		bad = bad || record.Answerable
		fmt.Fprintf(&labels, `{"index":%d,"grounded":%t,"duplicate_of":null}`+"\n", record.Index, grounded)
	}
	labelsFile := filepath.Join(dir, "labels.jsonl")
	if err := os.WriteFile(labelsFile, []byte(labels.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	served := srv.generated.Load() + srv.judged.Load()
	code, stdout, stderr := invoke("calibrate", recipe, "--in", out, "--labels", labelsFile, "--judged", judged)
	want := `labels: 4 records, 2 answerable, 1 not grounded, 0 duplicates

grounding: an answerable record is rejected when its rerank_score is below the cut-off
2 labelled answerable records, 1 of them not grounded; 2 without a rerank_score, kept at every cut-off
no cut-off to try: no labelled record has a rerank_score

dedup: a record is rejected when its nearest_similarity is at or above the cut-off
4 labelled records, 0 of them duplicates; 4 without a nearest_similarity, kept at every cut-off
no cut-off to try: no labelled record has a nearest_similarity

judge: a record is rejected when the judged dataset leaves it out; bad is not grounded
rejected  right  wrong  missed  precision  recall
2         1      1      0       0.500      1.000
`
	if code != 0 || stderr != "" || stdout != want {
		t.Errorf("exit %d, stderr %q, stdout:\n%s", code, stderr, stdout)
	}
	silent(t, "calibrate", stdout, stderr)
	if srv.generated.Load()+srv.judged.Load() != served {
		t.Error("calibrate called a model")
	}

	// A wrong label stops it with the line, not the line's text.
	if err := os.WriteFile(labelsFile, []byte(`{"index":0,"grounded":true,"duplicate_of":null,"QUESTION 1?":1}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	code, stdout, stderr = invoke("calibrate", recipe, "--in", out, "--labels", labelsFile)
	if code != 1 || stdout != "" || stderr != "datagen: labels line 1: is not one object with the members index, grounded and duplicate_of\n" {
		t.Errorf("a wrong label: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}

	// A report that cannot be written is a failure.
	if err := os.WriteFile(labelsFile, []byte(labels.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	var errs bytes.Buffer
	if code := calibrate(t.Context(), []string{recipe, "--in", out, "--labels", labelsFile}, failingWriter{}, &errs); code != 1 || errs.String() != "datagen: writing the report: the disk is full\n" {
		t.Errorf("an unwritable report: exit %d, stderr %q", code, errs.String())
	}

	// An interrupt ends it while a reader of the report does not read.
	ctx, cancel := context.WithCancel(t.Context())
	stalled := stalledWriter{writing: make(chan struct{}), release: make(chan struct{})}
	defer close(stalled.release)
	ended := make(chan int, 1)
	errs.Reset()
	go func() { ended <- calibrate(ctx, []string{recipe, "--in", out, "--labels", labelsFile}, stalled, &errs) }()
	<-stalled.writing
	cancel()
	if code := <-ended; code != 1 || errs.String() != "datagen: interrupted; no file was written\n" {
		t.Errorf("an interrupt while the report waits: exit %d, stderr %q", code, errs.String())
	}

	// And when its errors wait too, it ends without its message.
	ctx, cancel = context.WithCancel(t.Context())
	out1 := stalledWriter{writing: make(chan struct{}), release: make(chan struct{})}
	out2 := stalledWriter{writing: make(chan struct{}), release: make(chan struct{})}
	defer close(out1.release)
	defer close(out2.release)
	go func() { ended <- calibrate(ctx, []string{recipe, "--in", out, "--labels", labelsFile}, out1, out2) }()
	<-out1.writing
	cancel()
	select {
	case code := <-ended:
		if code != 1 {
			t.Errorf("an interrupt while the report and the errors wait: exit %d", code)
		}
	case <-time.After(10 * interruptMessageWait):
		t.Error("an interrupt while the report and the errors wait did not end it")
	}
}

// stalledWriter says when a write starts and holds it until it is released.
type stalledWriter struct{ writing, release chan struct{} }

func (w stalledWriter) Write(p []byte) (int, error) {
	close(w.writing)
	<-w.release
	return len(p), nil
}

// failingWriter writes nothing.
type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errors.New("the disk is full") }

func TestCalibrationTables(t *testing.T) {
	c := runner.Calibration{
		Labels: 5, Answerable: 4, NotGrounded: 2, Duplicates: 1,
		Grounding: runner.Sweep{Records: 3, Bad: 1, Unscored: 1, Cuts: []runner.Cut{
			{Cutoff: 0.125, Confusion: runner.Confusion{Missed: 1}},
			{Cutoff: 0.5, Confusion: runner.Confusion{Rejected: 2, Right: 1, Wrong: 1}},
		}},
		Dedup: runner.Sweep{Records: 4, Bad: 1, Unscored: 1, Cuts: []runner.Cut{
			{Cutoff: 0.9375, Confusion: runner.Confusion{Rejected: 1, Wrong: 1, Missed: 1}},
		}},
	}
	var b bytes.Buffer
	writeCalibration(&b, c)
	want := `labels: 5 records, 4 answerable, 2 not grounded, 1 duplicates

grounding: an answerable record is rejected when its rerank_score is below the cut-off
3 labelled answerable records, 1 of them not grounded; 1 without a rerank_score, kept at every cut-off
cut-off  rejected  right  wrong  missed  precision  recall
0.125    0         0      0      1       -          0.000
0.5      2         1      1      0       0.500      1.000

dedup: a record is rejected when its nearest_similarity is at or above the cut-off
4 labelled records, 1 of them duplicates; 1 without a nearest_similarity, kept at every cut-off
cut-off  rejected  right  wrong  missed  precision  recall
0.9375   1         0      1      1       0.000      0.000
`
	if b.String() != want {
		t.Errorf("got:\n%s\nwant:\n%s", b.String(), want)
	}
}
