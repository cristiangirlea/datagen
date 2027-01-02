package runner

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/cristiangirlea/datagen/internal/dataset"
	"github.com/cristiangirlea/datagen/internal/filter"
	"github.com/cristiangirlea/datagen/internal/recipe"
	"github.com/cristiangirlea/datagen/internal/rootfile"
)

const nightDate = "2006-01-02"
const nightReport = "diff.json"

// NightlyOptions describes one explicitly dated local run. Root already exists.
// The caller must serialize runs and keep the directory tree stable during them.
type NightlyOptions struct {
	Recipe, Root, Date string
	Parallel           int
}

// NightlySummary identifies the previous date, if any, and the generation summary.
type NightlySummary struct {
	Generation Summary
	Previous   string
	Report     DiffReport
}

func ValidNightDate(value string) bool {
	d, err := time.Parse(nightDate, value)
	return err == nil && d.Year() > 0 && d.Format(nightDate) == value
}

// Nightly runs the supplied recipe without changing its seed, and compares the
// current dataset with the latest earlier manifest-present night. It never schedules a run.
func Nightly(ctx context.Context, opt NightlyOptions) (NightlySummary, error) {
	var summary NightlySummary
	if !ValidNightDate(opt.Date) || opt.Root == "" || opt.Parallel < 1 || opt.Parallel > 4 {
		return summary, errors.New("nightly requires an explicit date (YYYY-MM-DD), an existing root and 1 to 4 workers")
	}
	if err := ctx.Err(); err != nil {
		return summary, err
	}
	// A recipe that asks for redaction ends here: the strict parser knows no such member.
	rec, err := recipe.Load(opt.Recipe)
	if err != nil {
		return summary, err
	}
	if !filepath.IsLocal(rec.Name) {
		return summary, errors.New("recipe name is not a local directory name")
	}
	if rec.Bridge != nil {
		return summary, errors.New("nightly bridge recipes are not enabled")
	}
	if !nightlyEndpoint(rec.Endpoint) {
		return summary, errors.New("nightly endpoint must name loopback or the configured cluster host host.k3d.internal")
	}
	if err := ctx.Err(); err != nil {
		return summary, err
	}
	rootPath, err := resolvedPath(opt.Root)
	if err != nil {
		return summary, err
	}
	root, err := os.OpenRoot(rootPath)
	if err != nil {
		return summary, err
	}
	defer root.Close()
	series, err := nightChild(root, rec.Name, true)
	if err != nil {
		return summary, err
	}
	defer series.Close()
	seriesPath := filepath.Join(rootPath, rec.Name)
	if err := verifyOutputFolder(series, seriesPath); err != nil {
		return summary, err
	}
	// A prior incompatible or damaged dataset must not consume model time
	// or leave a current immutable publication that cannot be retried.
	previous, err := previousNight(series, opt.Date)
	if err != nil {
		return summary, err
	}
	summary.Previous = previous
	var priorHash string
	if previous != "" {
		priorHash, err = preflightPrevious(ctx, filepath.Join(seriesPath, previous, "dataset"), rec)
		if err != nil {
			return summary, fmt.Errorf("previous night %s: %w", previous, err)
		}
	}
	if err := ctx.Err(); err != nil {
		return summary, err
	}
	night, err := nightChild(series, opt.Date, true)
	if err != nil {
		return summary, err
	}
	defer night.Close()
	current, err := nightChild(night, "dataset", true)
	if err != nil {
		return summary, err
	}
	defer current.Close()
	cache, err := nightChild(night, "cache", true)
	if err != nil {
		return summary, err
	}
	defer cache.Close()

	nightPath := filepath.Join(seriesPath, opt.Date)
	dataPath := filepath.Join(nightPath, "dataset")
	cachePath := filepath.Join(nightPath, "cache")
	checkPaths := func() error {
		for _, path := range []struct {
			root *os.Root
			name string
		}{
			{root, rootPath}, {series, seriesPath}, {night, nightPath}, {current, dataPath}, {cache, cachePath},
		} {
			if err := verifyOutputFolder(path.root, path.name); err != nil {
				return err
			}
		}
		return nil
	}
	if err := checkPaths(); err != nil {
		return summary, err
	}
	summary.Generation, err = runLoaded(ctx, Options{Recipe: opt.Recipe, Out: dataPath, Cache: cachePath, Parallel: opt.Parallel}, rec)
	if err != nil {
		return summary, err
	}
	if err := checkPaths(); err != nil {
		return summary, err
	}

	if previous == "" {
		// Still verify the current dataset and refuse an unexplained existing report.
		in, err := dataset.OpenCompleteContext(ctx, dataPath)
		if err != nil {
			return summary, err
		}
		defer in.Close()
		if _, err := acceptedRecords(ctx, in); err != nil {
			return summary, err
		}
		if _, err := night.Lstat(nightReport); !errors.Is(err, fs.ErrNotExist) {
			if err != nil {
				return summary, err
			}
			return summary, errors.New("report exists but there is no previous night")
		}
		return summary, ctx.Err()
	}
	diff, err := Diff(ctx, DiffOptions{Old: filepath.Join(seriesPath, previous, "dataset"), New: dataPath})
	if err != nil {
		return summary, fmt.Errorf("previous night %s: %w", previous, err)
	}
	if diff.Old.ManifestSHA256 != priorHash {
		return summary, errors.New("previous nightly manifest changed during the run")
	}
	summary.Report = diff
	text, err := diff.Text()
	if err != nil {
		return summary, err
	}
	if err := checkPaths(); err != nil {
		return summary, err
	}
	if err := ctx.Err(); err != nil {
		return summary, err
	}
	// A matching report from a retry is accepted without replacing it. Read at
	// most the expected length plus one, and refuse links or non-regular files.
	file, err := rootfile.Open(night, nightReport, nil)
	if errors.Is(err, fs.ErrNotExist) {
		return summary, publishOnce(ctx, night, nightReport, text)
	}
	if err != nil {
		return summary, err
	}
	defer file.Close()
	found, err := io.ReadAll(io.LimitReader(file, int64(len(text))+1))
	if err != nil {
		return summary, err
	}
	if !bytes.Equal(found, text) {
		return summary, errors.New("existing nightly report does not match the verified datasets")
	}
	return summary, ctx.Err()
}

// nightlyEndpoint limits this wrapper to the repository's trusted local
// model addresses. The named hosts still depend on the caller's trusted DNS
// and network configuration; the client follows no redirects and uses no proxy.
func nightlyEndpoint(endpoint string) bool {
	u, err := url.Parse(endpoint)
	if err != nil {
		return false
	}
	host := strings.ToLower(u.Hostname())
	if host == "localhost" || host == "host.k3d.internal" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func preflightPrevious(ctx context.Context, path string, rec *recipe.Recipe) (string, error) {
	in, err := dataset.OpenCompleteContext(ctx, path)
	if err != nil {
		return "", err
	}
	defer in.Close()
	m := in.Manifest
	if m.Recipe.Name != rec.Name || m.Recipe.Kind != rec.Kind || m.Seed != rec.Seed {
		return "", errors.New("nightly recipe name, kind or seed differs from the previous night")
	}
	if m.Judge != nil || m.Bridge != nil {
		return "", errors.New("previous nightly dataset is not an unjudged, unbridged generation")
	}
	if !generatedFilters(m.Filters, rec) {
		return "", errors.New("previous nightly dataset lacks a filter, lists one twice or out of order, or ran a filter that nightly generation does not, such as redaction")
	}
	if _, err := acceptedRecords(ctx, in); err != nil {
		return "", err
	}
	return in.ManifestSHA256, nil
}

// generatedFilters reports whether the filters listed are exactly those the recipe's kind runs here, in their order.
// The strict manifest reader refuses a member it does not know, but a filter's name is a value: a redaction filter
// would pass it. Generation lists every filter of its chain, also one that checked no record.
func generatedFilters(listed []dataset.FilterStat, rec *recipe.Recipe) bool {
	return slices.EqualFunc(listed, chainFor(rec).Stats(), func(found dataset.FilterStat, want filter.Stat) bool {
		return found.Name == want.Name
	})
}

// nightChild rejects an alias or non-directory and verifies the identity of
// the opened child. Its name is always one validated component.
func nightChild(parent *os.Root, name string, create bool) (*os.Root, error) {
	seen, err := parent.Lstat(name)
	if errors.Is(err, fs.ErrNotExist) && create {
		if err = parent.Mkdir(name, 0755); err != nil && !errors.Is(err, fs.ErrExist) {
			return nil, err
		}
		seen, err = parent.Lstat(name)
	}
	if err != nil {
		return nil, err
	}
	if !seen.IsDir() || seen.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("nightly directory %s is not a real directory", name)
	}
	child, err := parent.OpenRoot(name)
	if err != nil {
		return nil, err
	}
	actual, err := child.Stat(".")
	if err != nil || !os.SameFile(seen, actual) {
		child.Close()
		return nil, fmt.Errorf("nightly directory %s changed while opening", name)
	}
	return child, nil
}

// previousNight returns the latest earlier night that has a manifest, even
// when that manifest or dataset is invalid. No fallback on verification error.
func previousNight(series *os.Root, date string) (string, error) {
	children, err := fs.ReadDir(series.FS(), ".")
	if err != nil {
		return "", err
	}
	for i := len(children) - 1; i >= 0; i-- {
		name := children[i].Name()
		if name >= date || !ValidNightDate(name) {
			continue
		}
		child, err := nightChild(series, name, false)
		if err != nil {
			return "", err
		}
		data, err := nightChild(child, "dataset", false)
		child.Close()
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return "", err
		}
		_, err = data.Lstat(dataset.ManifestFile)
		data.Close()
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return "", err
		}
		return name, nil
	}
	return "", nil
}
