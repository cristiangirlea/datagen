package runner

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strconv"
	"strings"

	"github.com/cristiangirlea/datagen/internal/dataset"
	"github.com/cristiangirlea/datagen/internal/qa"
	"github.com/cristiangirlea/datagen/internal/recipe"
)

// DiffOptions compares the dataset directories Old and New; Out is the report file to write once, empty for none.
type DiffOptions struct {
	Old, New, Out string
}

// diffFormat changes when a reader of the report has to.
const diffFormat = 1

// DiffReport holds counts, hashes and the names of manifest members, never a record's text, an id, a path or a time: the same two datasets always give the same bytes.
type DiffReport struct {
	Format int    `json:"format"`
	Kind   string `json:"kind"`
	// Identical is true when the manifests are the same bytes, and with them the hashes of both JSONL files.
	Identical bool         `json:"identical"`
	Old       DiffSide     `json:"old"`
	New       DiffSide     `json:"new"`
	Accepted  AcceptedDiff `json:"accepted"`
	// The dotted names of the manifest members that differ, sorted: those under recipe, those under counts, filters and files, which follow from the records, and the rest.
	RecipeDiffers     []string `json:"recipe_differs"`
	ProvenanceDiffers []string `json:"provenance_differs"`
	ResultsDiffer     []string `json:"results_differ"`
}

// DiffSide names one of the two datasets by its hashes.
type DiffSide struct {
	ManifestSHA256 string         `json:"manifest_sha256"`
	RecipeSHA256   string         `json:"recipe_sha256"`
	Counts         dataset.Counts `json:"counts"`
}

// AcceptedDiff counts the accepted records of both datasets by their key: the task id, or the record's index in its recipe.
type AcceptedDiff struct {
	Added     int `json:"added"`
	Removed   int `json:"removed"`
	Changed   int `json:"changed"`
	Unchanged int `json:"unchanged"`
}

// Text is the report as JSON, indented like a manifest.
func (r DiffReport) Text() ([]byte, error) {
	text, err := json.MarshalIndent(r, "", "  ")
	return append(text, '\n'), err
}

// Diff verifies both datasets and compares them. Neither directory is written to, and Out is put in place only when everything was read and verified.
func Diff(ctx context.Context, opt DiffOptions) (DiffReport, error) {
	if err := ctx.Err(); err != nil {
		return DiffReport{}, err
	}
	same, err := sameDirectory(opt.Old, opt.New)
	if err != nil {
		return DiffReport{}, err
	}
	if same {
		return DiffReport{}, errors.New("the old and the new dataset are the same directory")
	}
	var outRoot *os.Root
	var outName string
	if opt.Out != "" {
		for _, dir := range []string{opt.Old, opt.New} {
			same, err := insideDirectory(outputFolder(opt.Out), dir)
			if err != nil {
				return DiffReport{}, err
			}
			if same {
				return DiffReport{}, errors.New("the report cannot go into a dataset directory")
			}
		}
		if outRoot, outName, err = openOutput(opt.Out); err != nil {
			return DiffReport{}, err
		}
		defer outRoot.Close()
	}
	older, err := dataset.OpenCompleteContext(ctx, opt.Old)
	if err != nil {
		return DiffReport{}, fmt.Errorf("old dataset: %w", err)
	}
	defer older.Close()
	newer, err := dataset.OpenCompleteContext(ctx, opt.New)
	if err != nil {
		return DiffReport{}, fmt.Errorf("new dataset: %w", err)
	}
	defer newer.Close()
	if os.SameFile(older.Directory, newer.Directory) {
		return DiffReport{}, errors.New("the old and the new dataset are the same directory")
	}
	if outRoot != nil {
		if err := verifyOutputFolder(outRoot, outputFolder(opt.Out), older.Directory, newer.Directory); err != nil {
			return DiffReport{}, err
		}
	}
	if was, is := older.Manifest.Recipe.Kind, newer.Manifest.Recipe.Kind; was != is {
		return DiffReport{}, fmt.Errorf("the datasets are of different kinds, %s and %s: their records cannot be matched", was, is)
	}
	before, err := acceptedRecords(ctx, older)
	if err != nil {
		return DiffReport{}, fmt.Errorf("old dataset: %w", err)
	}
	after, err := acceptedRecords(ctx, newer)
	if err != nil {
		return DiffReport{}, fmt.Errorf("new dataset: %w", err)
	}
	report := DiffReport{
		Format:    diffFormat,
		Kind:      newer.Manifest.Recipe.Kind,
		Identical: older.ManifestSHA256 == newer.ManifestSHA256,
		Old:       diffSide(older),
		New:       diffSide(newer),
		Accepted:  compareAccepted(before, after),
	}
	if report.RecipeDiffers, report.ProvenanceDiffers, report.ResultsDiffer, err = manifestDifferences(older.ManifestText, newer.ManifestText); err != nil {
		return DiffReport{}, err
	}
	// Empty files never enter the per-line cancellation check.
	if err := ctx.Err(); err != nil {
		return DiffReport{}, err
	}
	// The old dataset had the time in which the new one was read to change.
	if err := older.VerifyManifest(); err != nil {
		return DiffReport{}, fmt.Errorf("old dataset: %w", err)
	}
	if err := newer.VerifyManifest(); err != nil {
		return DiffReport{}, fmt.Errorf("new dataset: %w", err)
	}
	if opt.Out == "" {
		return report, nil
	}
	text, err := report.Text()
	if err != nil {
		return DiffReport{}, err
	}
	if err := verifyOutputFolder(outRoot, outputFolder(opt.Out), older.Directory, newer.Directory); err != nil {
		return DiffReport{}, err
	}
	if err := publishOnce(ctx, outRoot, outName, text); err != nil {
		return DiffReport{}, fmt.Errorf("output %s: %w", opt.Out, err)
	}
	return report, nil
}

// sameDirectory reports whether two paths lead to one directory.
func sameDirectory(a, b string) (bool, error) {
	first, err := os.Stat(a)
	if err != nil {
		return false, err
	}
	second, err := os.Stat(b)
	if err != nil {
		return false, err
	}
	return os.SameFile(first, second), nil
}

// resolvedPath is the absolute path, without links, of where the system goes with this one. Of link/.. Windows takes both away before it looks for a link; elsewhere the link is followed first.
func resolvedPath(given string) (string, error) {
	if runtime.GOOS == "windows" {
		given = filepath.Clean(given)
	}
	resolved, err := filepath.EvalSymlinks(given)
	if err != nil {
		return "", err
	}
	return filepath.Abs(resolved)
}

// insideDirectory resolves aliases before checking each ancestor of the output folder.
func insideDirectory(folder, datasetDir string) (bool, error) {
	resolved, err := resolvedPath(folder)
	if err != nil {
		return false, err
	}
	for {
		same, err := sameDirectory(resolved, datasetDir)
		if err != nil || same {
			return same, err
		}
		parent := filepath.Dir(resolved)
		if parent == resolved {
			return false, nil
		}
		resolved = parent
	}
}

// verifyOutputFolder compares the opened directory with its resolved path, and
// checks ancestry against the directories actually opened for reading. Directory
// trees must remain stable during publication; portable stat cannot lock ancestry.
func verifyOutputFolder(root *os.Root, folder string, inputs ...os.FileInfo) error {
	held, err := root.Stat(".")
	if err != nil {
		return err
	}
	resolved, err := resolvedPath(folder)
	if err != nil {
		return err
	}
	current, err := os.Stat(resolved)
	if err != nil {
		return err
	}
	if !os.SameFile(held, current) {
		return errors.New("output folder changed while checking the report")
	}
	for {
		for _, input := range inputs {
			if os.SameFile(current, input) {
				return errors.New("the report cannot go into a dataset directory")
			}
		}
		parent := filepath.Dir(resolved)
		if parent == resolved {
			return nil
		}
		resolved = parent
		current, err = os.Stat(resolved)
		if err != nil {
			return err
		}
	}
}

func diffSide(in *dataset.Input) DiffSide {
	return DiffSide{ManifestSHA256: in.ManifestSHA256, RecipeSHA256: in.Manifest.Recipe.SHA256, Counts: in.Manifest.Counts}
}

// acceptedRecords is the hash of every line of data.jsonl by the record's key. Without the recipe it holds the files to what they and the manifest say of each other: the counts, the filters, and an index for every record.
func acceptedRecords(ctx context.Context, in *dataset.Input) (map[string][sha256.Size]byte, error) {
	counts := in.Manifest.Counts
	rejected, by := map[int]bool{}, map[string]int{}
	isQA := in.Manifest.Recipe.Kind == "qa"
	// How many records grounded checked: every one with a quote that reached it, and no other.
	grounded := 0
	err := eachLine(in, dataset.RejectsFile, maxRejectLineBytes, func(n int, line []byte) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		r, ok := dataset.ParseReject(line)
		if !ok || r.Index < 0 || r.Index >= counts.Records || rejected[r.Index] {
			return fmt.Errorf("%s line %d is not the one reject of a record of this dataset", dataset.RejectsFile, n)
		}
		if isQA {
			checked, ok := groundedChecked(r)
			if !ok {
				return fmt.Errorf("%s line %d has no qa record that its filter can have rejected", dataset.RejectsFile, n)
			}
			if checked {
				grounded++
			}
		}
		rejected[r.Index] = true
		by[r.Filter]++
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(rejected) != counts.Rejected {
		return nil, fmt.Errorf("%s has %d records, its manifest counts %d rejected", dataset.RejectsFile, len(rejected), counts.Rejected)
	}
	listed := 0
	reached := counts.Records
	seen := map[string]bool{}
	for _, stat := range in.Manifest.Filters {
		if seen[stat.Name] || stat.Name == "" || stat.Rejected != by[stat.Name] || stat.Checked < stat.Rejected || stat.Checked > reached || (unscopedFilter(stat.Name) && stat.Checked != reached) ||
			!reflect.DeepEqual(stat, dataset.NewFilterStat(stat.Name, stat.Checked, stat.Rejected)) {
			return nil, errFiltersDiffer
		}
		seen[stat.Name] = true
		listed += stat.Rejected
		reached -= stat.Rejected
	}
	// A reject of a filter the manifest does not list, or a filter it lists twice.
	if listed != counts.Rejected {
		return nil, errFiltersDiffer
	}

	records := map[string][sha256.Size]byte{}
	next := 0
	err = eachLine(in, dataset.DataFile, maxLineBytes, func(n int, line []byte) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		// Records are written in recipe order, so a line's index is the next one that was not rejected.
		for rejected[next] {
			next++
		}
		key, ok := recordKey(in.Manifest.Recipe.Kind, next, line)
		_, twice := records[key]
		if !ok || twice || n > counts.Accepted {
			return fmt.Errorf("%s line %d is not the accepted record that %s and %s leave for it", dataset.DataFile, n, dataset.ManifestFile, dataset.RejectsFile)
		}
		if isQA {
			quotes, ok := hasQuotes(line)
			if !ok {
				return fmt.Errorf("%s line %d is not a qa record", dataset.DataFile, n)
			}
			if quotes {
				grounded++
			}
		}
		records[key] = sha256.Sum256(line)
		next++
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(records) != counts.Accepted {
		return nil, fmt.Errorf("%s has %d records, its manifest counts %d accepted", dataset.DataFile, len(records), counts.Accepted)
	}
	for _, stat := range in.Manifest.Filters {
		if isQA && stat.Name == "grounded" && stat.Checked != grounded {
			return nil, errFiltersDiffer
		}
	}
	if err := in.VerifyManifest(); err != nil {
		return nil, err
	}
	return records, nil
}

// groundedChecked reports whether the grounded filter checked a record that was rejected by it or by a filter after it. A duplicate is kept as the model's reply, a reject of the judge as the record's line.
func groundedChecked(r dataset.Reject) (checked, ok bool) {
	switch r.Filter {
	case "grounded":
		return true, true
	case "duplicate":
		reply, err := qa.ParseReply(r.Raw)
		return reply.Quote != "" || len(reply.History) > 0, err == nil
	case "judge":
		return hasQuotes([]byte(r.Raw))
	}
	return false, true
}

// hasQuotes reports whether the qa record has a quote, of its answer or in its history: those are the records the grounded filter checks.
func hasQuotes(line []byte) (quotes, ok bool) {
	var record struct {
		Answerable *bool             `json:"answerable"`
		History    []json.RawMessage `json:"history"`
	}
	if err := json.Unmarshal(line, &record); err != nil || record.Answerable == nil {
		return false, false
	}
	return *record.Answerable || len(record.History) > 0, true
}

func unscopedFilter(name string) bool {
	switch name {
	case "complete", "schema", "scenario", "duplicate", "judge":
		return true
	}
	return false
}

var errFiltersDiffer = fmt.Errorf("%s: its filters member is not what %s gives", dataset.ManifestFile, dataset.RejectsFile)

// recordKey is what a record is matched by in the other dataset: a task's id, which outlives a change of the task list, and for the other kinds the index.
func recordKey(kind string, index int, line []byte) (key string, ok bool) {
	switch kind {
	case "task":
		if !singleIdentity(line, "id") {
			return "", false
		}
		var task struct {
			ID string `json:"id"`
		}
		// The decoder puts U+FFFD for malformed UTF-8 and lone surrogates, which would make one key of two ids: no valid id has it.
		if err := json.Unmarshal(line, &task); err != nil || !recipe.ValidTaskID(task.ID) {
			return "", false
		}
		return task.ID, true
	case "qa":
		if !singleIdentity(line, "index") {
			return "", false
		}
		found, _, err := qa.ParseLine(line)
		return strconv.Itoa(index), err == nil && found == index
	}
	return strconv.Itoa(index), json.Valid(line)
}

// singleIdentity requires an exact, unique top-level identity member.
// Other fields are not schema-validated by diff.
func singleIdentity(line []byte, name string) bool {
	dec := json.NewDecoder(bytes.NewReader(line))
	start, err := dec.Token()
	if err != nil || start != json.Delim('{') {
		return false
	}
	seen := false
	for dec.More() {
		token, err := dec.Token()
		if err != nil {
			return false
		}
		key, ok := token.(string)
		if !ok {
			return false
		}
		if strings.EqualFold(key, name) {
			if seen || key != name {
				return false
			}
			seen = true
		}
		var skip json.RawMessage
		if err := dec.Decode(&skip); err != nil {
			return false
		}
	}
	return seen && json.Valid(line)
}

func compareAccepted(before, after map[string][sha256.Size]byte) AcceptedDiff {
	var d AcceptedDiff
	for key, is := range after {
		was, found := before[key]
		switch {
		case !found:
			d.Added++
		case was != is:
			d.Changed++
		default:
			d.Unchanged++
		}
	}
	d.Removed = len(before) - d.Changed - d.Unchanged
	return d
}

// manifestDifferences reads the manifests as JSON rather than member by member: one added to dataset.Manifest later is compared too.
func manifestDifferences(before, after []byte) (recipe, provenance, results []string, err error) {
	was, err := manifestMembers(before)
	if err != nil {
		return nil, nil, nil, err
	}
	is, err := manifestMembers(after)
	if err != nil {
		return nil, nil, nil, err
	}
	// Inside an object of their own, so that they are named recipe.sha256 and so on, as the others are.
	take := func(members map[string]any, names ...string) map[string]any {
		taken := map[string]any{}
		for _, name := range names {
			taken[name] = members[name]
			delete(members, name)
		}
		return taken
	}
	recipe = differing("", take(was, "recipe"), take(is, "recipe"))
	results = differing("", take(was, "counts", "filters", "files"), take(is, "counts", "filters", "files"))
	return recipe, differing("", was, is), results, nil
}

func manifestMembers(text []byte) (map[string]any, error) {
	dec := json.NewDecoder(bytes.NewReader(text))
	// A seed beyond 2^53 is not a float64.
	dec.UseNumber()
	var members map[string]any
	err := dec.Decode(&members)
	return members, err
}

// differing lists the members that are not the same in both objects; an object that only one side has is named alone.
func differing(prefix string, before, after map[string]any) []string {
	// Never nil: the report has an empty list, not null.
	found := []string{}
	all := maps.Clone(before)
	maps.Copy(all, after)
	for _, name := range slices.Sorted(maps.Keys(all)) {
		was, inBefore := before[name]
		is, inAfter := after[name]
		wasObject, ok := was.(map[string]any)
		isObject, both := is.(map[string]any)
		switch {
		case ok && both:
			found = append(found, differing(prefix+name+".", wasObject, isObject)...)
		case inBefore != inAfter || !reflect.DeepEqual(was, is):
			found = append(found, prefix+name)
		}
	}
	return found
}
