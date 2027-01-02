// Command datagen generates a dataset directory from a recipe, has a second model judge one, and compares two.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"os/signal"
	"syscall"

	"github.com/cristiangirlea/datagen/internal/recipe"
	"github.com/cristiangirlea/datagen/internal/runner"
)

const usage = `usage: datagen run <recipe.json> -o <dir> [--parallel N] [--cache DIR]
       datagen judge <recipe.json> --in <dir> -o <dir> [--parallel N] [--cache DIR]
                     [--judge-endpoint URL] [--judge-model ID] [--judge-file-sha256 HEX] [--judge-family NAME]
       datagen calibrate <recipe.json> --in <dir> --labels <file> [--judged <dir>]
       datagen corpus -o <corpus.jsonl> [--max-chars N] <file.md | dir>...
       datagen diff <old-dir> <new-dir> [-o <report.json>]
       datagen nightly <recipe.json> --root <dir> --date YYYY-MM-DD [--parallel N]`

func main() {
	// The HTTP transport logs bytes a server sends unasked, and those can repeat a prompt.
	log.SetOutput(io.Discard)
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
	case "judge":
		return judgeDataset(ctx, args[1:], stdout, stderr)
	case "calibrate":
		return calibrate(ctx, args[1:], stdout, stderr)
	case "corpus":
		return buildCorpus(ctx, args[1:], stdout, stderr)
	case "diff":
		return diffDatasets(ctx, args[1:], stdout, stderr)
	case "nightly":
		return nightlyRun(ctx, args[1:], stdout, stderr)
	case "help", "-h", "--help":
		fmt.Fprintln(stdout, usage)
		return 0
	}
	return usageError(stderr, fmt.Sprintf("unknown command %q", args[0]))
}

// common is the flags both commands have.
type common struct {
	out      *string
	parallel *int
	cache    *string
}

func commonFlags(fs *flag.FlagSet) common {
	fs.SetOutput(io.Discard)
	return common{out: fs.String("o", "", ""), parallel: fs.Int("parallel", 4, ""), cache: fs.String("cache", ".cache", "")}
}

// parse returns the recipe file, or the exit code when the arguments already decided it.
func (c common) parse(fs *flag.FlagSet, args []string, stdout, stderr io.Writer) (recipe string, code int, done bool) {
	recipe, code, done = recipeArg(fs, args, stdout, stderr)
	if done {
		return "", code, true
	}
	switch {
	case *c.out == "":
		return "", usageError(stderr, "-o <dir> is required"), true
	case *c.parallel < 1:
		return "", usageError(stderr, "--parallel must be at least 1"), true
	case *c.cache == "":
		return "", usageError(stderr, "--cache must not be empty"), true
	}
	return recipe, 0, false
}

// recipeArg parses the flags and returns the one recipe file, or the exit code when the arguments already decided it.
func recipeArg(fs *flag.FlagSet, args []string, stdout, stderr io.Writer) (recipe string, code int, done bool) {
	recipes, code, done := positionals(fs, args, stdout, stderr)
	if done {
		return "", code, true
	}
	if len(recipes) != 1 {
		return "", usageError(stderr, "expected one recipe file"), true
	}
	return recipes[0], 0, false
}

// positionals parses the flags and returns the other arguments, or the exit code when the arguments already decided it.
func positionals(fs *flag.FlagSet, args []string, stdout, stderr io.Writer) (given []string, code int, done bool) {
	// The flag package stops at the first positional argument; flags may follow it.
	for rest := args; len(rest) > 0; {
		if err := fs.Parse(rest); err != nil {
			if errors.Is(err, flag.ErrHelp) {
				fmt.Fprintln(stdout, usage)
				return nil, 0, true
			}
			return nil, usageError(stderr, err.Error()), true
		}
		rest = fs.Args()
		if len(rest) > 0 {
			given = append(given, rest[0])
			rest = rest[1:]
		}
	}
	return given, 0, false
}

func runRecipe(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("datagen run", flag.ContinueOnError)
	flags := commonFlags(fs)
	recipeFile, code, done := flags.parse(fs, args, stdout, stderr)
	if done {
		return code
	}
	summary, err := runner.Run(ctx, runner.Options{Recipe: recipeFile, Out: *flags.out, Cache: *flags.cache, Parallel: *flags.parallel})
	if err != nil {
		fmt.Fprintf(stderr, "datagen: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "%d records, %d accepted, %d rejected, %d model calls, %d cache hits\n",
		summary.Records, summary.Accepted, summary.Rejected, summary.Calls, summary.CacheHits)
	// A second line only for a recipe that used its bridge.
	if summary.BridgeCalls+summary.BridgeCacheHits > 0 {
		fmt.Fprintf(stdout, "%d bridge calls, %d cache hits\n", summary.BridgeCalls, summary.BridgeCacheHits)
	}
	return 0
}

func judgeDataset(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("datagen judge", flag.ContinueOnError)
	flags := commonFlags(fs)
	in := fs.String("in", "", "")
	var override recipe.JudgeOverride
	fs.StringVar(&override.Endpoint, "judge-endpoint", "", "")
	fs.StringVar(&override.ModelID, "judge-model", "", "")
	fs.StringVar(&override.FileSHA256, "judge-file-sha256", "", "")
	fs.StringVar(&override.Family, "judge-family", "", "")
	recipeFile, code, done := flags.parse(fs, args, stdout, stderr)
	if done {
		return code
	}
	if *in == "" {
		return usageError(stderr, "--in <dir> is required")
	}
	summary, err := runner.Judge(ctx, runner.JudgeOptions{
		Recipe: recipeFile, In: *in, Out: *flags.out, Cache: *flags.cache, Parallel: *flags.parallel, Override: override,
	})
	if err != nil {
		fmt.Fprintf(stderr, "datagen: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "%d records judged, %d kept, %d rejected, %d model calls, %d cache hits\n",
		summary.Records, summary.Accepted, summary.Rejected, summary.Calls, summary.CacheHits)
	return 0
}

func usageError(stderr io.Writer, problem string) int {
	fmt.Fprintf(stderr, "datagen: %s\n%s\n", problem, usage)
	return 2
}
