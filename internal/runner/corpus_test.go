package runner

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/corpus"
	"github.com/cristiangirlea/datagen/internal/rootfile"
)

// markdownFolder makes a folder of Markdown files, makes it the current one and returns it.
func markdownFolder(t *testing.T, files map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	for name, text := range files {
		path := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	t.Chdir(dir)
	return dir
}

// entries lists every name under dir, so a test sees a file left behind.
func entries(t *testing.T, dir string) []string {
	t.Helper()
	var names []string
	filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err == nil && path != dir {
			rel, _ := filepath.Rel(dir, path)
			names = append(names, filepath.ToSlash(rel))
		}
		return nil
	})
	slices.Sort(names)
	return names
}

func TestBuildCorpus(t *testing.T) {
	dir := markdownFolder(t, map[string]string{
		// A byte order mark and CRLF line ends, as editors on Windows write them.
		"top.md":        "\xef\xbb\xbfintro <b> & \"q\"\r\n\r\n# One\r\none\r\n# Empty\r\n",
		"docs/b.md":     "# B\nbee",
		"docs/a.md":     "# A\naa\n## A2\néé",
		"docs/skip.txt": "# not Markdown\nx",
		// Only whitespace the bridge refuses (no-break and ideographic spaces) before the heading: no document, no number.
		"docs/sub/c.md": "\u00a0\u3000\n# C\nc",
		"docs/sub/d.MD": "upper case is not *.md",
	})
	sum, err := BuildCorpus(context.Background(), CorpusOptions{Out: "out.jsonl", MaxChars: 8192, Paths: []string{"top.md", "docs"}})
	if err != nil {
		t.Fatal(err)
	}
	want := `{"id":"top.md#1","text":"intro <b> & \"q\""}
{"id":"top.md#2","text":"# One\none"}
{"id":"docs/a.md#1","text":"# A\naa"}
{"id":"docs/a.md#2","text":"## A2\néé"}
{"id":"docs/b.md#1","text":"# B\nbee"}
{"id":"docs/sub/c.md#1","text":"# C\nc"}
`
	data, err := os.ReadFile(filepath.Join(dir, "out.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != want {
		t.Errorf("out.jsonl =\n%s\nwant\n%s", data, want)
	}
	if want := (CorpusSummary{Documents: 6, Files: 4, Longest: 15}); sum != want {
		t.Errorf("summary %+v, want %+v", sum, want)
	}
	c, err := corpus.Parse(data)
	if err != nil || len(c.Documents) != 6 || c.Documents[3].Text != "## A2\néé" {
		t.Errorf("corpus.Parse: %v, %+v", err, c)
	}
	// The same inputs give the same bytes.
	if _, err := BuildCorpus(context.Background(), CorpusOptions{Out: "again.jsonl", MaxChars: 8192, Paths: []string{"./top.md", "docs/"}}); err != nil {
		t.Fatal(err)
	}
	if again, err := os.ReadFile(filepath.Join(dir, "again.jsonl")); err != nil || string(again) != want {
		t.Errorf("a second build gave %q (%v)", again, err)
	}
	if runtime.GOOS == "windows" {
		if _, err := BuildCorpus(context.Background(), CorpusOptions{Out: "win.jsonl", MaxChars: 8192, Paths: []string{`docs\sub`}}); err != nil {
			t.Fatal(err)
		}
		if got, err := os.ReadFile(filepath.Join(dir, "win.jsonl")); err != nil || string(got) != `{"id":"docs/sub/c.md#1","text":"# C\nc"}`+"\n" {
			t.Errorf("a backslash path gave %q (%v)", got, err)
		}
	}
}

func TestBuildCorpusCutsAtMaxChars(t *testing.T) {
	dir := markdownFolder(t, map[string]string{"long.md": "# H\n\n" + strings.Repeat("é", 10)})
	sum, err := BuildCorpus(context.Background(), CorpusOptions{Out: "out.jsonl", MaxChars: 4, Paths: []string{"long.md"}})
	if err != nil {
		t.Fatal(err)
	}
	want := `{"id":"long.md#1","text":"# H"}
{"id":"long.md#2","text":"éééé"}
{"id":"long.md#3","text":"éééé"}
{"id":"long.md#4","text":"éé"}
`
	if data, err := os.ReadFile(filepath.Join(dir, "out.jsonl")); err != nil || string(data) != want {
		t.Errorf("out.jsonl = %q (%v), want %q", data, err, want)
	}
	if sum.Longest != 4 || sum.Documents != 4 {
		t.Errorf("summary %+v", sum)
	}
}

func TestBuildCorpusRefusals(t *testing.T) {
	files := map[string]string{
		"docs/a.md":      "# A\nsecret alpha",
		"bad.md":         "# Bad\nsecret beta\n\xff secret gamma\n",
		"headings.md":    "# Only\n\n## Headings\n",
		"existing.jsonl": "keep me",
	}
	abs, err := filepath.Abs(os.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	type refusal struct {
		name  string
		out   string
		paths []string
		want  string
	}
	cases := []refusal{
		{"an absolute path", "out.jsonl", []string{filepath.Join(abs, "a.md")}, "the path must be relative to the current folder"},
		{"a path with a leading slash", "out.jsonl", []string{"/docs/a.md"}, "the path must be relative to the current folder"},
		{"a path out by ..", "out.jsonl", []string{"../a.md"}, "the path must stay inside the current folder"},
		{"a path that cleans to ..", "out.jsonl", []string{"docs/../.."}, "the path must stay inside the current folder"},
		{"a file given twice", "out.jsonl", []string{"docs/a.md", "./docs"}, "docs/a.md is given twice (by docs/a.md and by ./docs): its ids would repeat"},
		{"not UTF-8, named without its text", "out.jsonl", []string{"docs/a.md", "bad.md"}, "bad.md: line 3 is not valid UTF-8"},
		{"no documents", "out.jsonl", []string{"headings.md"}, "no documents: the files hold no section with text"},
		{"a missing file", "out.jsonl", []string{"missing.md"}, "missing.md"},
		{"an existing output", "existing.jsonl", []string{"docs"}, "output existing.jsonl: exists; it is left as it is"},
		{"a missing output folder", filepath.Join("nowhere", "out.jsonl"), []string{"docs"}, "output folder: "},
	}
	if runtime.GOOS == "windows" {
		cases = append(cases,
			refusal{"a drive", "out.jsonl", []string{"C:docs"}, "the path must be relative"},
			refusal{"a share", "out.jsonl", []string{`\\host\share\a.md`}, "the path must be relative"},
			refusal{"out by backslashes", "out.jsonl", []string{`docs\..\..\a.md`}, "the path must stay inside"},
		)
	}
	dir := markdownFolder(t, files)
	before := entries(t, dir)
	for _, tc := range cases {
		_, err := BuildCorpus(context.Background(), CorpusOptions{Out: tc.out, MaxChars: 8192, Paths: tc.paths})
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want an error with %q", tc.name, err, tc.want)
		} else if strings.Contains(err.Error(), "secret") {
			t.Errorf("%s: the error quotes a document: %v", tc.name, err)
		}
		if after := entries(t, dir); !reflect.DeepEqual(after, before) {
			t.Errorf("%s: the folder holds %v, want %v", tc.name, after, before)
		}
	}
	if data, err := os.ReadFile(filepath.Join(dir, "existing.jsonl")); err != nil || string(data) != "keep me" {
		t.Errorf("the existing output was changed to %q (%v)", data, err)
	}
	for _, n := range []int{0, 8193} {
		if _, err := BuildCorpus(context.Background(), CorpusOptions{Out: "out.jsonl", MaxChars: n, Paths: []string{"docs"}}); err == nil {
			t.Errorf("max characters %d was taken", n)
		}
	}
}

func TestBuildCorpusFollowsNoLinkOut(t *testing.T) {
	outside := t.TempDir()
	if err := os.WriteFile(filepath.Join(outside, "x.md"), []byte("# Out\nsecret"), 0o644); err != nil {
		t.Fatal(err)
	}
	dir := markdownFolder(t, map[string]string{"d/real.md": "# Real\nr"})
	if err := os.Symlink(outside, "linked"); err != nil {
		t.Skipf("this system does not let the test make a link: %v", err)
	}
	if err := os.Symlink(filepath.Join(outside, "x.md"), filepath.Join("d", "out.md")); err != nil {
		t.Fatal(err)
	}
	for _, paths := range [][]string{{"linked/x.md"}, {"linked"}, {"d/out.md"}} {
		if _, err := BuildCorpus(context.Background(), CorpusOptions{Out: "out.jsonl", MaxChars: 8192, Paths: paths}); err == nil {
			t.Errorf("%v: a link out of the folder was followed", paths)
		}
	}
	// In a directory, a link is not a regular file: it is passed over.
	if _, err := BuildCorpus(context.Background(), CorpusOptions{Out: "out.jsonl", MaxChars: 8192, Paths: []string{"d"}}); err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(filepath.Join(dir, "out.jsonl")); err != nil || string(data) != `{"id":"d/real.md#1","text":"# Real\nr"}`+"\n" {
		t.Errorf("out.jsonl = %q (%v)", data, err)
	}
}

// stagedCancel is cancelled when it is first asked, and records what the folder held at that moment.
type stagedCancel struct {
	context.Context
	look func() []string
	seen []string
}

func (c *stagedCancel) Err() error {
	if c.seen == nil {
		c.seen = c.look()
	}
	return context.Canceled
}

func TestBuildCorpusLeavesNoFileOnFailure(t *testing.T) {
	dir := markdownFolder(t, map[string]string{"a.md": "# A\na"})
	before := entries(t, dir)
	real := rootfile.Link
	t.Cleanup(func() { rootfile.Link = real })
	linkFailed := errors.New("link refused")
	rootfile.Link = func(*os.Root, string, string) error { return linkFailed }
	if _, err := BuildCorpus(context.Background(), CorpusOptions{Out: "out.jsonl", MaxChars: 8192, Paths: []string{"a.md"}}); !errors.Is(err, linkFailed) {
		t.Errorf("a failing link: %v", err)
	}
	if after := entries(t, dir); !reflect.DeepEqual(after, before) {
		t.Errorf("after a failed link the folder holds %v, want %v", after, before)
	}
	rootfile.Link = real

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	// Cancelled once the temporary file is written: it is removed and nothing is linked.
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	linked := false
	rootfile.Link = func(*os.Root, string, string) error { linked = true; return nil }
	staging := &stagedCancel{Context: context.Background(), look: func() []string { return entries(t, dir) }}
	if err := publishOnce(staging, root, "out.jsonl", []byte("{}\n")); !errors.Is(err, context.Canceled) || linked {
		t.Errorf("a build cancelled after staging: %v, linked %t", err, linked)
	}
	rootfile.Link = real
	// Sorted, the temporary name comes first.
	if len(staging.seen) != len(before)+1 || !strings.HasPrefix(staging.seen[0], ".datagen-") || !strings.HasSuffix(staging.seen[0], ".tmp") {
		t.Errorf("when cancelled the folder held %v, want the temporary file beside %v", staging.seen, before)
	}
	if after := entries(t, dir); !reflect.DeepEqual(after, before) {
		t.Errorf("after a build cancelled while staging the folder holds %v, want %v", after, before)
	}

	if _, err := BuildCorpus(ctx, CorpusOptions{Out: "out.jsonl", MaxChars: 8192, Paths: []string{"a.md"}}); !errors.Is(err, context.Canceled) {
		t.Errorf("a cancelled build: %v", err)
	}
	if after := entries(t, dir); !reflect.DeepEqual(after, before) {
		t.Errorf("after a cancelled build the folder holds %v, want %v", after, before)
	}
}

func TestPublishedCleanupFailureLeavesReport(t *testing.T) {
	dir := t.TempDir()
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	real := rootfile.Link
	t.Cleanup(func() { rootfile.Link = real })
	rootfile.Link = func(root *os.Root, from, to string) error {
		if err := real(root, from, to); err != nil {
			return err
		}
		return root.Remove(from)
	}
	err = publishOnce(t.Context(), root, "report.json", []byte("{}\n"))
	var cleanup *publishedCleanupError
	if !errors.As(err, &cleanup) {
		t.Fatalf("expected committed cleanup failure, got %v", err)
	}
	if got := string(mustRead(t, filepath.Join(dir, "report.json"))); got != "{}\n" {
		t.Fatalf("report=%q", got)
	}
	rootfile.Link = real
	if err := publishOnce(t.Context(), root, "report.json", []byte("different")); err == nil {
		t.Fatal("overwrote report")
	}
	if got := string(mustRead(t, filepath.Join(dir, "report.json"))); got != "{}\n" {
		t.Fatalf("report=%q", got)
	}
}

func TestBuildCorpusSaysWhatACleanupFailureLeft(t *testing.T) {
	dir := markdownFolder(t, map[string]string{"a.md": "# A\na"})
	real := rootfile.Link
	t.Cleanup(func() { rootfile.Link = real })
	rootfile.Link = func(root *os.Root, from, to string) error {
		if err := real(root, from, to); err != nil {
			return err
		}
		return root.Remove(from)
	}
	_, err := BuildCorpus(t.Context(), CorpusOptions{Out: "out.jsonl", MaxChars: 8192, Paths: []string{"a.md"}})
	if err == nil || !strings.HasPrefix(err.Error(), "output out.jsonl: the corpus is written, but its temporary file is left: ") {
		t.Errorf("err = %v", err)
	}
	if got := string(mustRead(t, filepath.Join(dir, "out.jsonl"))); !strings.Contains(got, `"text":`) {
		t.Errorf("the corpus holds %q", got)
	}
}
