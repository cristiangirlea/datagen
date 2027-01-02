package main

import (
	"context"
	"flag"
	"fmt"
	"io"

	"github.com/cristiangirlea/datagen/internal/runner"
)

func nightlyRun(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("datagen nightly", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	root := fs.String("root", "", "")
	date := fs.String("date", "", "")
	parallel := fs.Int("parallel", 4, "")
	file, code, done := recipeArg(fs, args, stdout, stderr)
	if done {
		return code
	}
	if *root == "" || !runner.ValidNightDate(*date) || *parallel < 1 || *parallel > 4 {
		return usageError(stderr, "nightly requires --root, --date YYYY-MM-DD and --parallel between 1 and 4")
	}
	result, err := runner.Nightly(ctx, runner.NightlyOptions{Recipe: file, Root: *root, Date: *date, Parallel: *parallel})
	if err != nil {
		fmt.Fprintf(stderr, "datagen: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "nightly %s: %d kept, %d rejected, %d model calls, %d cache hits\n", *date, result.Generation.Accepted, result.Generation.Rejected, result.Generation.Calls, result.Generation.CacheHits)
	if result.Previous != "" {
		fmt.Fprintf(stdout, "compared with %s\n", result.Previous)
	}
	return 0
}
