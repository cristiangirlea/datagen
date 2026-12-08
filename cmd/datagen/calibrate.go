package main

import (
	"bytes"
	"context"
	"flag"
	"fmt"
	"io"
	"strconv"
	"text/tabwriter"
	"time"

	"github.com/cristiangirlea/datagen/internal/runner"
)

func calibrate(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("datagen calibrate", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	in := fs.String("in", "", "")
	labels := fs.String("labels", "", "")
	judged := fs.String("judged", "", "")
	recipeFile, code, done := recipeArg(fs, args, stdout, stderr)
	if done {
		return code
	}
	judgedGiven := false
	fs.Visit(func(f *flag.Flag) { judgedGiven = judgedGiven || f.Name == "judged" })
	switch {
	case judgedGiven && *judged == "":
		return usageError(stderr, "--judged must not be empty")
	case *in == "":
		return usageError(stderr, "--in <dir> is required")
	case *labels == "":
		return usageError(stderr, "--labels <file> is required")
	}
	finished := make(chan error, 1)
	go func() {
		c, err := runner.Calibrate(runner.CalibrateOptions{Recipe: recipeFile, In: *in, Labels: *labels, Judged: *judged})
		if err != nil {
			finished <- err
			return
		}
		// The report is the result: one that could not be written is a failure.
		var report bytes.Buffer
		writeCalibration(&report, c)
		if _, err := stdout.Write(report.Bytes()); err != nil {
			finished <- fmt.Errorf("writing the report: %w", err)
			return
		}
		finished <- nil
	}()
	select {
	case err := <-finished:
		if err != nil {
			fmt.Fprintf(stderr, "datagen: %v\n", err)
			return 1
		}
		return 0
	case <-ctx.Done():
		// Calibration writes no file: an interrupt ends it at once, also while it waits on a file still being written or on a reader of its report or its errors.
		said := make(chan struct{})
		go func() {
			fmt.Fprintln(stderr, "datagen: interrupted; no file was written")
			close(said)
		}()
		select {
		case <-said:
		case <-time.After(interruptMessageWait):
		}
		return 1
	}
}

// interruptMessageWait is how long an interrupted calibration waits for its message to be taken.
const interruptMessageWait = time.Second

// writeCalibration prints the counts and one table per filter; the tool chooses no cut-off.
func writeCalibration(w io.Writer, c runner.Calibration) {
	fmt.Fprintf(w, "labels: %d records, %d answerable, %d not grounded, %d duplicates\n",
		c.Labels, c.Answerable, c.NotGrounded, c.Duplicates)
	fmt.Fprintln(w)
	fmt.Fprintln(w, "grounding: an answerable record is rejected when its rerank_score is below the cut-off")
	writeSweep(w, c.Grounding, "labelled answerable records", "not grounded", "rerank_score")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "dedup: a record is rejected when its nearest_similarity is at or above the cut-off")
	writeSweep(w, c.Dedup, "labelled records", "duplicates", "nearest_similarity")
	if c.Judge != nil {
		fmt.Fprintln(w)
		fmt.Fprintln(w, "judge: a record is rejected when the judged dataset leaves it out; bad is not grounded")
		table := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
		fmt.Fprintln(table, "rejected\tright\twrong\tmissed\tprecision\trecall")
		fmt.Fprintln(table, confusionCells(*c.Judge))
		table.Flush()
	}
}

func writeSweep(w io.Writer, s runner.Sweep, records, bad, number string) {
	fmt.Fprintf(w, "%d %s, %d of them %s; %d without a %s, kept at every cut-off\n", s.Records, records, s.Bad, bad, s.Unscored, number)
	if len(s.Cuts) == 0 {
		fmt.Fprintf(w, "no cut-off to try: no labelled record has a %s\n", number)
		return
	}
	table := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(table, "cut-off\trejected\tright\twrong\tmissed\tprecision\trecall")
	for _, cut := range s.Cuts {
		fmt.Fprintf(table, "%s\t%s\n", strconv.FormatFloat(cut.Cutoff, 'g', -1, 64), confusionCells(cut.Confusion))
	}
	table.Flush()
}

func confusionCells(c runner.Confusion) string {
	return fmt.Sprintf("%d\t%d\t%d\t%d\t%s\t%s", c.Rejected, c.Right, c.Wrong, c.Missed, rate(c.Precision()), rate(c.Recall()))
}

// rate is a share with three decimals, or a dash when it has no records to be a share of.
func rate(v *float64) string {
	if v == nil {
		return "-"
	}
	return strconv.FormatFloat(*v, 'f', 3, 64)
}
