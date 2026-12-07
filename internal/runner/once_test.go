package runner

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/cache"
	"github.com/cristiangirlea/datagen/internal/recipe"
	"github.com/cristiangirlea/datagen/internal/rootfile"
)

// What every refusal of a directory that holds something else ends with.
const elsewhereText = "; use a new directory, or remove data.jsonl, rejects.jsonl and manifest.json"

const anotherRecipes = "output directory: the directory holds another dataset: manifest.json is another recipe's" + elsewhereText

var datasetNames = []string{"data.jsonl", "manifest.json", "rejects.jsonl"}

// identities is each file of the output directory as the filesystem knows it now.
func (s *space) identities() map[string]os.FileInfo {
	s.t.Helper()
	// A root's Lstat takes the identity now; os.Stat on Windows looks it up by path only when two are compared.
	root, err := os.OpenRoot(s.out)
	if err != nil {
		s.t.Fatal(err)
	}
	defer root.Close()
	found := map[string]os.FileInfo{}
	for _, name := range s.outNames() {
		info, err := root.Lstat(name)
		if err != nil {
			s.t.Fatal(err)
		}
		found[name] = info
	}
	return found
}

// untouched fails the test unless every file that was there is still the same file, last written when it was.
func (s *space) untouched(before map[string]os.FileInfo) {
	s.t.Helper()
	now := s.identities()
	for name, was := range before {
		is, ok := now[name]
		if !ok {
			s.t.Errorf("%s is gone", name)
			continue
		}
		if !os.SameFile(was, is) || !was.ModTime().Equal(is.ModTime()) || was.Size() != is.Size() {
			s.t.Errorf("%s was written again: it is another file, or has another time or size", name)
		}
	}
}

// links replaces the hard link for the rest of the test.
func links(t *testing.T, link func(root *os.Root, oldname, newname string) error) {
	t.Helper()
	real := rootfile.Link
	rootfile.Link = link
	t.Cleanup(func() { rootfile.Link = real })
}

// The two-record recipe of several tests, and the same with another seed: another recipe.
const (
	twoMembers      = `"seed": 0, "prompt": "Write a job posting.", "per_input": 2`
	twoOtherMembers = `"seed": 50, "prompt": "Write a job posting.", "per_input": 2`
	twoData         = "{\"title\":\"Job 0\",\"salary\":0}\n{\"title\":\"Job 1\",\"salary\":1}\n"
)

func TestAnotherRecipeIsRefusedBeforeAnyRequest(t *testing.T) {
	f := newFake(t, good)
	s := newSpace(t)
	s.write(recipeText(f.URL, twoMembers))
	s.mustRun(1)
	earlier := s.dataset()
	if earlier[0] != twoData {
		t.Fatalf("data.jsonl = %q", earlier[0])
	}
	before := s.identities()
	entries := len(s.entries())

	// Another seed means other records: the directory holds the dataset of the first recipe, and stays so.
	s.write(recipeText(f.URL, twoOtherMembers))
	if _, err := s.run(1); err == nil || err.Error() != anotherRecipes {
		t.Fatalf("err = %v, want %q", err, anotherRecipes)
	}
	if f.count() != 2 || len(s.entries()) != entries {
		t.Errorf("%d requests and %d cache entries, want the 2 and %d of the first run: the refused run asks for nothing", f.count(), len(s.entries()), entries)
	}
	if got := s.dataset(); got != earlier {
		t.Errorf("the refused run changed the dataset:\n got %q\nwant %q", got, earlier)
	}
	if got := s.outNames(); !reflect.DeepEqual(got, datasetNames) {
		t.Errorf("the refused run left %v in the output directory", got)
	}
	s.untouched(before)

	// In a directory of its own the second recipe runs, and the first one's dataset is still its own.
	first := s.out
	s.out = filepath.Join(filepath.Dir(first), "out of the second")
	if summary, want := s.mustRun(1), (Summary{Records: 2, Accepted: 2, Calls: 2}); summary != want {
		t.Errorf("in a new directory: summary %+v, want %+v", summary, want)
	}
	if got := s.file("data.jsonl"); got != "{\"title\":\"Job 50\",\"salary\":50}\n{\"title\":\"Job 51\",\"salary\":51}\n" {
		t.Errorf("data.jsonl = %q", got)
	}
	s.out = first
	if got := s.dataset(); got != earlier {
		t.Errorf("the first dataset changed:\n got %q\nwant %q", got, earlier)
	}

	// Or in the same directory, once the three files are removed.
	for _, name := range datasetNames {
		if err := os.Remove(filepath.Join(s.out, name)); err != nil {
			t.Fatal(err)
		}
	}
	if summary, want := s.mustRun(1), (Summary{Records: 2, Accepted: 2, CacheHits: 2}); summary != want {
		t.Errorf("after the files were removed: summary %+v, want %+v", summary, want)
	}
	s.complete()
}

func TestRunFinishesAPublishThatStopped(t *testing.T) {
	stops := []struct {
		name   string
		stopAt string   // the final name whose link fails
		left   []string // what the stopped publish put in place
	}{
		{"after the manifest", "data.jsonl", []string{"manifest.json"}},
		{"after the manifest and data.jsonl", "rejects.jsonl", []string{"data.jsonl", "manifest.json"}},
	}
	for _, stop := range stops {
		t.Run(stop.name, func(t *testing.T) {
			f := newFake(t, mixed)
			s := newSpace(t)
			text := recipeText(f.URL, mixedMembers)
			s.write(text)

			// The disk gives out at one link of the publish; every reply is cached by then.
			real := rootfile.Link
			links(t, func(root *os.Root, oldname, newname string) error {
				if newname == stop.stopAt {
					return &os.LinkError{Op: "link", Old: "a.tmp", New: newname, Err: errors.New("the disk gave out")}
				}
				return real(root, oldname, newname)
			})
			_, err := s.run(4)
			if want := "output directory: " + stop.stopAt + ": link a.tmp " + stop.stopAt + ": the disk gave out; the dataset is incomplete: run the same recipe again to finish it"; err == nil || err.Error() != want {
				t.Fatalf("the run that stops: err = %v, want %q", err, want)
			}
			rootfile.Link = real
			if got := s.outNames(); !reflect.DeepEqual(got, stop.left) {
				t.Fatalf("the stopped publish left %v, want %v", got, stop.left)
			}
			if f.count() != 8 {
				t.Fatalf("%d requests, want 8", f.count())
			}
			sum := sha256.Sum256([]byte(text))
			want := map[string]string{
				"data.jsonl":    mixedData,
				"rejects.jsonl": mixedRejects,
				"manifest.json": strings.NewReplacer("RECIPE-SHA256", hex.EncodeToString(sum[:]), "SERVER", f.URL).Replace(mixedManifest),
			}
			for _, name := range stop.left {
				if got := s.file(name); got != want[name] {
					t.Errorf("%s after the stop:\n got %q\nwant %q", name, got, want[name])
				}
			}
			before := s.identities()

			// Another recipe is refused before any request, and nothing changes.
			s.write(recipeText(f.URL, twoMembers))
			if _, err := s.run(4); err == nil || err.Error() != anotherRecipes {
				t.Errorf("another recipe's run: err = %v, want %q", err, anotherRecipes)
			}
			if got := s.outNames(); !reflect.DeepEqual(got, stop.left) {
				t.Errorf("the refused run left %v in the output directory, want %v", got, stop.left)
			}
			s.untouched(before)

			// The same recipe finishes the publish from the cache, and what was in place stays the file it was.
			s.write(text)
			summary := s.mustRun(4)
			if f.count() != 8 {
				t.Errorf("%d requests after the stop, want 0", f.count()-8)
			}
			if want := (Summary{Records: 8, Accepted: 3, Rejected: 5, Calls: 0, CacheHits: 8}); summary != want {
				t.Errorf("summary %+v, want %+v", summary, want)
			}
			for name, content := range want {
				if got := s.file(name); got != content {
					t.Errorf("%s after the publish was finished:\n got %q\nwant %q", name, got, content)
				}
			}
			s.complete()
			if got := s.outNames(); !reflect.DeepEqual(got, datasetNames) {
				t.Errorf("the output directory holds %v", got)
			}
			s.untouched(before)
		})
	}
}

func TestFileChangedAfterTheRunIsRefusedAndLeftAsItIs(t *testing.T) {
	const added = "{\"title\":\"Added by hand\",\"salary\":1}\n"
	for _, name := range []string{"data.jsonl", "rejects.jsonl"} {
		t.Run(name, func(t *testing.T) {
			f := newFake(t, mixed)
			s := newSpace(t)
			s.write(recipeText(f.URL, mixedMembers))
			s.mustRun(4)
			published := s.dataset()

			// One more line than the manifest's hash covers.
			changed := s.file(name) + added
			if err := os.WriteFile(filepath.Join(s.out, name), []byte(changed), 0o644); err != nil {
				t.Fatal(err)
			}
			before := s.identities()
			for rerun := 1; rerun <= 2; rerun++ {
				_, err := s.run(4)
				if want := "output directory: " + name + " does not match its manifest: it was changed after it was written; remove the dataset files and run again"; err == nil || err.Error() != want {
					t.Fatalf("rerun %d: err = %v, want %q", rerun, err, want)
				}
				if got := s.file(name); got != changed {
					t.Errorf("rerun %d: %s = %q, want it left as it was changed", rerun, name, got)
				}
				if got := s.outNames(); !reflect.DeepEqual(got, datasetNames) {
					t.Errorf("rerun %d: the output directory holds %v", rerun, got)
				}
				s.untouched(before)
			}
			if f.count() != 8 {
				t.Errorf("%d requests, want the 8 of the first run", f.count())
			}

			// As the message says: without the three files the same recipe writes the dataset again, from the cache.
			for _, name := range datasetNames {
				if err := os.Remove(filepath.Join(s.out, name)); err != nil {
					t.Fatal(err)
				}
			}
			if summary, want := s.mustRun(4), (Summary{Records: 8, Accepted: 3, Rejected: 5, CacheHits: 8}); summary != want {
				t.Errorf("after the files were removed: summary %+v, want %+v", summary, want)
			}
			if got := s.dataset(); got != published {
				t.Errorf("the dataset written again:\n got %q\nwant %q", got, published)
			}
		})
	}
}

func TestCancelAfterTheFetchPhasePublishesNothing(t *testing.T) {
	const interrupted = "interrupted; every reply is cached and nothing was published"
	f := newFake(t, good)
	s := newSpace(t)
	// The two phases are called as Run calls them, the interrupt between them.
	s.write(recipeText(f.URL, twoMembers))
	rec, err := recipe.Load(s.recipe)
	if err != nil {
		t.Fatal(err)
	}
	store, err := cache.Open(s.cache)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	keys, calls, hits, err := fetch(ctx, rec, store, fastClient(), 1)
	if err != nil || len(keys) != 2 || calls != 2 || hits != 0 {
		t.Fatalf("fetch = %v, %d calls, %d hits, %v", keys, calls, hits, err)
	}
	cancel()
	if _, err = write(ctx, rec, store, keys, s.dir(rec)); err == nil || err.Error() != interrupted {
		t.Fatalf("write after the interrupt: err = %v", err)
	}
	if got := s.outNames(); len(got) != 0 {
		t.Errorf("the interrupted run left %v in the output directory", got)
	}

	// With no record to stop at, the interrupt is seen at the last moment, before the first link.
	none := newSpace(t)
	none.out = s.out
	none.write(recipeText(f.URL, `"seed": 0, "prompt": "Write a job posting.", "per_input": 0`))
	empty, err := recipe.Load(none.recipe)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = write(ctx, empty, store, nil, s.dir(empty)); err == nil || err.Error() != interrupted {
		t.Fatalf("write of no records after the interrupt: err = %v", err)
	}
	if got := s.outNames(); len(got) != 0 {
		t.Errorf("the interrupted run of no records left %v in the output directory", got)
	}

	// The same keys without the interrupt: the write phase alone publishes, with no further request.
	summary, err := write(context.Background(), rec, store, keys, s.dir(rec))
	if err != nil || summary != (Summary{Records: 2, Accepted: 2}) {
		t.Fatalf("write = %+v, %v", summary, err)
	}
	if got := s.file("data.jsonl"); got != twoData {
		t.Errorf("data.jsonl = %q", got)
	}
	s.complete()
	before := s.identities()

	// Interrupted beside its own complete dataset, a run still says so and still changes nothing.
	if _, err = write(ctx, rec, store, keys, s.dir(rec)); err == nil || err.Error() != interrupted {
		t.Errorf("write beside the dataset after the interrupt: err = %v", err)
	}
	if got := s.outNames(); !reflect.DeepEqual(got, datasetNames) {
		t.Errorf("the output directory holds %v", got)
	}
	s.untouched(before)
	if f.count() != 2 {
		t.Errorf("%d requests in total, want 2", f.count())
	}
}

func TestDirectoriesWithoutHardLinksFailBeforeAnyRequest(t *testing.T) {
	f := newFake(t, good)
	real := rootfile.Link
	// without stands for a filesystem that has no hard links under that directory.
	without := func(dir string) {
		links(t, func(root *os.Root, oldname, newname string) error {
			if root.Name() == dir {
				return &os.LinkError{Op: "link", Old: oldname, New: newname, Err: errors.New("function not implemented")}
			}
			return real(root, oldname, newname)
		})
	}
	for _, which := range []string{"output", "cache"} {
		t.Run(which, func(t *testing.T) {
			s := newSpace(t)
			s.write(recipeText(f.URL, twoMembers))
			dir := s.out
			if which == "cache" {
				dir = s.cache
			}
			without(dir)
			_, err := s.run(1)
			prefix, suffix := which+" directory: the "+which+" directory needs a filesystem with hard links: link .datagen-", ".tmp: function not implemented"
			if err == nil || !strings.HasPrefix(err.Error(), prefix) || !strings.HasSuffix(err.Error(), suffix) {
				t.Errorf("err = %v, want %q, the two temporary names and %q", err, prefix, suffix)
			}
			for _, dir := range []string{s.out, s.cache} {
				if entries, err := os.ReadDir(dir); err == nil && len(entries) != 0 {
					t.Errorf("the refused run left %d files in %s", len(entries), dir)
				}
			}
		})
	}
	if f.count() != 0 {
		t.Errorf("%d requests were made", f.count())
	}
}
