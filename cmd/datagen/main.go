// Command datagen generates a dataset directory from a recipe.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"syscall"

	"github.com/cristiangirlea/datagen/internal/runner"
)

const usage = "usage: datagen run <recipe.json> -o <dir> [--parallel N] [--cache DIR]"

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	// After the first signal the default handling is back: a second Ctrl+C ends the process at once.
	go func() {
		<-ctx.Done()
		stop()
	}()
	os.Exit(run(ctx, os.Args[1:], os.Stdout, os.Stderr))
}

// run returns the exit code: 0 done, 1 the run failed, 2 the arguments are wrong.
func run(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprintln(stderr, usage)
		return 2
	}
	switch args[0] {
	case "run":
		return runRecipe(ctx, args[1:], stdout, stderr)
	case "help", "-h", "--help":
		fmt.Fprintln(stdout, usage)
		return 0
	}
	return usageError(stderr, fmt.Sprintf("unknown command %q", args[0]))
}

func runRecipe(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("datagen run", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	out := fs.String("o", "", "")
	parallel := fs.Int("parallel", 4, "")
	cacheDir := fs.String("cache", ".cache", "")
	var recipes []string
	// The flag package stops at the first positional argument; flags may follow the recipe.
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
			recipes = append(recipes, rest[0])
			rest = rest[1:]
		}
	}
	switch {
	case len(recipes) != 1:
		return usageError(stderr, "expected one recipe file")
	case *out == "":
		return usageError(stderr, "-o <dir> is required")
	case *parallel < 1:
		return usageError(stderr, "--parallel must be at least 1")
	case *cacheDir == "":
		return usageError(stderr, "--cache must not be empty")
	}
	summary, err := runner.Run(ctx, runner.Options{Recipe: recipes[0], Out: *out, Cache: *cacheDir, Parallel: *parallel})
	if err != nil {
		fmt.Fprintf(stderr, "datagen: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "%d records, %d accepted, %d rejected, %d model calls, %d cache hits\n",
		summary.Records, summary.Accepted, summary.Rejected, summary.Calls, summary.CacheHits)
	return 0
}

func usageError(stderr io.Writer, problem string) int {
	fmt.Fprintf(stderr, "datagen: %s\n%s\n", problem, usage)
	return 2
}
