package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCorpusArgumentErrors(t *testing.T) {
	cases := []struct {
		name    string
		args    []string
		problem string
	}{
		{"no output", []string{"corpus", "a.md"}, "-o <corpus.jsonl> is required"},
		{"no paths", []string{"corpus", "-o", "c.jsonl"}, "expected at least one Markdown file or directory"},
		{"max zero", []string{"corpus", "-o", "c.jsonl", "--max-chars", "0", "a.md"}, "--max-chars must be 1 to 8192"},
		{"max over the bridge's limit", []string{"corpus", "a.md", "-o", "c.jsonl", "--max-chars=8193"}, "--max-chars must be 1 to 8192"},
		{"an unknown flag", []string{"corpus", "-o", "c.jsonl", "--deep", "a.md"}, "flag provided but not defined: -deep"},
	}
	for _, tc := range cases {
		code, stdout, stderr := invoke(tc.args...)
		if want := "datagen: " + tc.problem + "\n" + usageLine; code != 2 || stdout != "" || stderr != want {
			t.Errorf("%s: exit %d, stdout %q, stderr %q; want exit 2 and stderr %q", tc.name, code, stdout, stderr, want)
		}
	}
	if code, stdout, stderr := invoke("corpus", "-h"); code != 0 || stdout != usageLine || stderr != "" {
		t.Errorf("corpus -h: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
}

func TestCorpus(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	if err := os.MkdirAll("docs", 0o755); err != nil {
		t.Fatal(err)
	}
	for name, text := range map[string]string{"docs/a.md": "# A\naaaa\n# B\nbb", "one.md": "ééé"} {
		if err := os.WriteFile(filepath.FromSlash(name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// Flags after the paths, and the default of --max-chars.
	code, stdout, stderr := invoke("corpus", "one.md", "docs", "-o", "c.jsonl")
	if want := "corpus: 3 documents from 2 files; the longest has 8 characters\n"; code != 0 || stdout != want || stderr != "" {
		t.Errorf("exit %d, stdout %q, stderr %q; want %q", code, stdout, stderr, want)
	}
	if data, err := os.ReadFile("c.jsonl"); err != nil || !strings.HasPrefix(string(data), `{"id":"one.md#1","text":"ééé"}`+"\n") {
		t.Errorf("c.jsonl = %q (%v)", data, err)
	}

	// A failure is one line on stderr, exit 1.
	code, stdout, stderr = invoke("corpus", "-o", "c.jsonl", "docs")
	if code != 1 || stdout != "" || stderr != "datagen: output c.jsonl: exists; it is left as it is\n" {
		t.Errorf("an existing output: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	var out, errOut bytes.Buffer
	code = run(ctx, []string{"corpus", "-o", "d.jsonl", "docs"}, &out, &errOut)
	if code != 1 || out.String() != "" || errOut.String() != "datagen: interrupted; no file was written\n" {
		t.Errorf("an interrupt: exit %d, stdout %q, stderr %q", code, out.String(), errOut.String())
	}
	if _, err := os.Stat("d.jsonl"); !os.IsNotExist(err) {
		t.Errorf("the interrupted build left d.jsonl (%v)", err)
	}
}
