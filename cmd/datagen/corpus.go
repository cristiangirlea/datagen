package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"

	"github.com/cristiangirlea/datagen/internal/bridge"
	"github.com/cristiangirlea/datagen/internal/runner"
)

func buildCorpus(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("datagen corpus", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	out := fs.String("o", "", "")
	maxChars := fs.Int("max-chars", bridge.MaxTextChars, "")
	var paths []string
	// The flag package stops at the first positional argument; flags may follow the paths.
	for rest := args; len(rest) > 0; {
		if err := fs.Parse(rest); err != nil {
			if errors.Is(err, flag.ErrHelp) {
				fmt.Fprintln(stdout, usage)
				return 0
			}
			return usageError(stderr, err.Error())
		}
		rest = fs.Args()
		if len(rest) > 0 {
			paths = append(paths, rest[0])
			rest = rest[1:]
		}
	}
	switch {
	case *out == "":
		return usageError(stderr, "-o <corpus.jsonl> is required")
	case *maxChars < 1 || *maxChars > bridge.MaxTextChars:
		return usageError(stderr, fmt.Sprintf("--max-chars must be 1 to %d", bridge.MaxTextChars))
	case len(paths) == 0:
		return usageError(stderr, "expected at least one Markdown file or directory")
	}
	// Synchronous: the build removes its temporary file before it returns, and it checks for an interrupt between files.
	summary, err := runner.BuildCorpus(ctx, runner.CorpusOptions{Out: *out, MaxChars: *maxChars, Paths: paths})
	switch {
	case errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded):
		fmt.Fprintln(stderr, "datagen: interrupted; no file was written")
		return 1
	case err != nil:
		fmt.Fprintf(stderr, "datagen: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "corpus: %d documents from %d files; the longest has %d characters\n", summary.Documents, summary.Files, summary.Longest)
	return 0
}
