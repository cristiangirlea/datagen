package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"

	"github.com/cristiangirlea/datagen/internal/runner"
)

func diffDatasets(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("datagen diff", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	out := fs.String("o", "", "")
	dirs, code, done := positionals(fs, args, stdout, stderr)
	if done {
		return code
	}
	outGiven := false
	fs.Visit(func(f *flag.Flag) { outGiven = outGiven || f.Name == "o" })
	switch {
	case len(dirs) != 2 || dirs[0] == "" || dirs[1] == "":
		return usageError(stderr, "expected two dataset directories, the old one first")
	case outGiven && *out == "":
		return usageError(stderr, "-o must not be empty")
	}
	report, err := runner.Diff(ctx, runner.DiffOptions{Old: dirs[0], New: dirs[1], Out: *out})
	switch {
	case errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded):
		fmt.Fprintln(stderr, "datagen: interrupted; no file was written")
		return 1
	case err != nil:
		fmt.Fprintf(stderr, "datagen: %v\n", err)
		return 1
	}
	if *out != "" {
		a := report.Accepted
		fmt.Fprintf(stdout, "diff: %d added, %d removed, %d changed, %d unchanged\n", a.Added, a.Removed, a.Changed, a.Unchanged)
		return 0
	}
	// The report is the result: one that could not be written is a failure.
	text, err := report.Text()
	if err == nil {
		_, err = stdout.Write(text)
	}
	if err != nil {
		fmt.Fprintf(stderr, "datagen: writing the report: %v\n", err)
		return 1
	}
	return 0
}
