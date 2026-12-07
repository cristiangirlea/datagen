package dataset

import (
	"context"
	"errors"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"sort"
	"strings"
	"sync"
	"testing"

	"github.com/cristiangirlea/datagen/internal/rootfile"
)

// SHA-256 of the texts the tests write, computed outside this code.
const (
	emptySHA  = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
	oldSHA    = "971b040b3d14fd4e2d98d3fb913c7bd2b8b6710647c348c3d31c63f7b003c88b" // {"old":1}\n
	newSHA    = "f995c37562ceb6d218111d15200affc05bfb61a7d5272a8b9b413fd2d6ee574f" // {"new":1}\n
	firstSHA  = "bf20f4dba6bc003cd8cff16f46564261b17827dda50d8139e7b776eb8e057797" // {"first":1}\n
	secondSHA = "0395ac09cff1a750da0b160dbdf680356dc695a61e6878eeec86c1ffb3743535" // {"second":1}\n
)

// recipeSHA stands for the hash of the recipe being run, and otherRecipeSHA for that of another: 64 hex characters, visibly not real ones.
const (
	recipeSHA      = "aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11"
	otherRecipeSHA = "bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22"
)

// What every refusal of a directory that holds something else ends with.
const elsewhereText = "; use a new directory, or remove data.jsonl, rejects.jsonl and manifest.json"

const (
	notThisRuns    = "the directory holds another dataset: manifest.json is not the one this run writes" + elsewhereText
	anotherRecipes = "the directory holds another dataset: manifest.json is another recipe's" + elsewhereText
)

// foreign is the refusal of files no run of this tool left.
func foreign(what string) string {
	return "the directory holds files this tool did not write: " + what + elsewhereText
}

// mismatch is the refusal of a JSONL file that is not the one its manifest names.
func mismatch(name string) string {
	return name + " does not match its manifest: it was changed after it was written; remove the dataset files and run again"
}

var ctx = context.Background()

func read(t *testing.T, dir, name string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func names(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	out := []string{}
	for _, e := range entries {
		out = append(out, e.Name())
	}
	sort.Strings(out)
	return out
}

var finalNames = []string{"data.jsonl", "manifest.json", "rejects.jsonl"}

// prepare is the check a run of the recipe makes before its first model call.
func prepare(dir string) error {
	d, err := Open(dir, recipeSHA)
	if err == nil {
		err = d.Close()
	}
	return err
}

// opened is the directory as a run holds it from its start, closed when the test ends.
func opened(t *testing.T, dir string) *Dir {
	t.Helper()
	d, err := Open(dir, recipeSHA)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { d.Close() })
	return d
}

// writer is a run up to its publish: the directory opened, and one record accepted.
func writer(t *testing.T, d *Dir, record string) *Writer {
	t.Helper()
	w, err := d.Create()
	if err != nil {
		t.Fatal(err)
	}
	if err := w.Accept(record); err != nil {
		t.Fatal(err)
	}
	return w
}

// fresh is the writer of the dataset whose files are those of whole().
func fresh(t *testing.T, dir string) *Writer {
	t.Helper()
	return writer(t, opened(t, dir), `{"new":1}`)
}

func sampleManifest() Manifest {
	temperature := 0.8
	return Manifest{
		Recipe:   RecipeInfo{SHA256: recipeSHA, Name: "postings", Kind: "record"},
		Endpoint: "http://127.0.0.1:8081/v1",
		Model:    ModelInfo{ID: "gpt-oss-20b"},
		Sampling: Sampling{Temperature: &temperature, MaxTokens: 64},
		Seed:     7,
		Counts:   Counts{Records: 4, Accepted: 1, Rejected: 3},
		Filters: []FilterStat{
			NewFilterStat("complete", 4, 1),
			NewFilterStat("schema", 3, 2),
			NewFilterStat("later", 0, 0),
		},
	}
}

// manifestText is sampleManifest as Commit writes it beside files with these hashes.
func manifestText(dataSHA, rejectsSHA string) string {
	return `{
  "recipe": {
    "sha256": "` + recipeSHA + `",
    "name": "postings",
    "kind": "record"
  },
  "endpoint": "http://127.0.0.1:8081/v1",
  "model": {
    "id": "gpt-oss-20b",
    "file_sha256": ""
  },
  "sampling": {
    "temperature": 0.8,
    "max_tokens": 64
  },
  "seed": 7,
  "counts": {
    "records": 4,
    "accepted": 1,
    "rejected": 3
  },
  "filters": [
    {
      "name": "complete",
      "checked": 4,
      "rejected": 1,
      "acceptance_rate": 0.75
    },
    {
      "name": "schema",
      "checked": 3,
      "rejected": 2,
      "acceptance_rate": 0.3333333333333333
    },
    {
      "name": "later",
      "checked": 0,
      "rejected": 0,
      "acceptance_rate": null
    }
  ],
  "files": {
    "data.jsonl": {
      "sha256": "` + dataSHA + `"
    },
    "rejects.jsonl": {
      "sha256": "` + rejectsSHA + `"
    }
  }
}
`
}

// bystanders are files in the directory that are not the tool's, one of them under a name that looks like the tool's.
func bystanders() map[string]string {
	return map[string]string{"notes.txt": "not ours\n", ".datagen-publish.lock": "not a lock\n"}
}

// with is the bystanders and these files.
func with(files map[string]string) map[string]string {
	all := bystanders()
	maps.Copy(all, files)
	return all
}

// whole is the complete dataset that fresh publishes.
func whole() map[string]string {
	return map[string]string{
		"data.jsonl":    "{\"new\":1}\n",
		"rejects.jsonl": "",
		"manifest.json": manifestText(newSHA, emptySHA),
	}
}

// earlier is a complete dataset of the same recipe with another record, as a run with other replies wrote it.
func earlier() map[string]string {
	return map[string]string{
		"data.jsonl":    "{\"old\":1}\n",
		"rejects.jsonl": "",
		"manifest.json": manifestText(oldSHA, emptySHA),
	}
}

func seed(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	for name, content := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// sorted is the names a directory seeded with these files holds.
func sorted(files map[string]string) []string {
	out := []string{}
	for name := range files {
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

// holds fails the test unless the directory holds exactly these files with these contents: nothing else was put in place and no temporary file is left.
func holds(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	if got, want := names(t, dir), sorted(files); !reflect.DeepEqual(got, want) {
		t.Errorf("the directory holds %v, want %v", got, want)
		return
	}
	for name, want := range files {
		if got := read(t, dir, name); got != want {
			t.Errorf("%s = %q, want %q", name, got, want)
		}
	}
}

// identities is each file as the filesystem knows it now.
func identities(t *testing.T, dir string) map[string]os.FileInfo {
	t.Helper()
	// A root's Lstat takes the identity now; os.Stat on Windows looks it up by path only when two are compared.
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	found := map[string]os.FileInfo{}
	for _, name := range names(t, dir) {
		info, err := root.Lstat(name)
		if err != nil {
			t.Fatal(err)
		}
		found[name] = info
	}
	return found
}

func TestIdentitiesTellAReplacementWithTheSameBytesAndTime(t *testing.T) {
	dir := t.TempDir()
	seed(t, dir, map[string]string{"data.jsonl": "{\"new\":1}\n"})
	was := identities(t, dir)["data.jsonl"]

	// Another file with the same bytes and the same time takes the name.
	seed(t, dir, map[string]string{"replacement": "{\"new\":1}\n"})
	replacement := filepath.Join(dir, "replacement")
	if err := os.Chtimes(replacement, was.ModTime(), was.ModTime()); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, filepath.Join(dir, "data.jsonl")); err != nil {
		t.Fatal(err)
	}
	is := identities(t, dir)["data.jsonl"]
	if !was.ModTime().Equal(is.ModTime()) || was.Size() != is.Size() {
		t.Fatalf("the replacement has time %v and size %d, want the %v and %d of the file it replaced", is.ModTime(), is.Size(), was.ModTime(), was.Size())
	}
	if os.SameFile(was, is) {
		t.Error("a replacement with the same bytes and time is taken for the file it replaced")
	}
}

// untouched fails the test unless every file that was there is still the same file, last written when it was.
func untouched(t *testing.T, dir string, before map[string]os.FileInfo) {
	t.Helper()
	now := identities(t, dir)
	for name, was := range before {
		is, ok := now[name]
		if !ok {
			t.Errorf("%s is gone", name)
			continue
		}
		if !os.SameFile(was, is) || !was.ModTime().Equal(is.ModTime()) || was.Size() != is.Size() {
			t.Errorf("%s was written again: it is another file, or has another time or size", name)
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

var errDisk = errors.New("the disk gave out")

// failLinkTo makes the link to that final name fail, as a disk that gives out there, until the returned function is called.
func failLinkTo(t *testing.T, name string) (heal func()) {
	t.Helper()
	real := rootfile.Link
	rootfile.Link = func(root *os.Root, oldname, newname string) error {
		if newname == name {
			return &os.LinkError{Op: "link", Old: "a.tmp", New: newname, Err: errDisk}
		}
		return real(root, oldname, newname)
	}
	heal = func() { rootfile.Link = real }
	t.Cleanup(heal)
	return heal
}

// beforeLinkTo runs act once, just before the link to that final name: after the publish has decided what to do.
func beforeLinkTo(t *testing.T, name string, act func()) {
	t.Helper()
	real, done := rootfile.Link, false
	links(t, func(root *os.Root, oldname, newname string) error {
		if newname == name && !done {
			done = true
			act()
		}
		return real(root, oldname, newname)
	})
}

func TestCommitWritesTheThreeFiles(t *testing.T) {
	dir := t.TempDir()
	seed(t, dir, bystanders())
	w, err := opened(t, dir).Create()
	if err != nil {
		t.Fatal(err)
	}
	if err := w.Accept(" {\"z\": 1.50, \"a\": [1e3, \"x  y\"],\n \"m\": {\"k\": null}, \"t\": \"<b> & é\"} \n"); err != nil {
		t.Fatal(err)
	}
	if err := w.Accept(`{"z":2}`); err != nil {
		t.Fatal(err)
	}
	if err := w.Reject(Reject{Index: 1, Filter: "complete", Reason: `finish_reason is "length", not "stop"`, Raw: "{\"z\":\n <b> & é"}); err != nil {
		t.Fatal(err)
	}
	if err := w.Reject(Reject{Index: 3, Filter: "schema", Reason: "content is not a single JSON value", Raw: ""}); err != nil {
		t.Fatal(err)
	}
	staged := 0
	for _, name := range names(t, dir) {
		if _, bystander := bystanders()[name]; bystander {
			continue
		}
		staged++
		// 26 characters of crypto/rand text between the prefix and the suffix.
		if !strings.HasPrefix(name, ".datagen-") || !strings.HasSuffix(name, ".tmp") || len(name) != len(".datagen-.tmp")+26 {
			t.Errorf("temporary file %q is not .datagen-<random>.tmp", name)
		}
	}
	if staged != 2 {
		t.Fatalf("before Commit the directory holds %v, want two temporary files", names(t, dir))
	}
	if err := w.Commit(ctx, sampleManifest()); err != nil {
		t.Fatal(err)
	}
	wantData := `{"z":1.50,"a":[1e3,"x  y"],"m":{"k":null},"t":"<b> & é"}` + "\n" + `{"z":2}` + "\n"
	wantRejects := `{"index":1,"filter":"complete","reason":"finish_reason is \"length\", not \"stop\"","raw":"{\"z\":\n <b> & é"}` + "\n" +
		`{"index":3,"filter":"schema","reason":"content is not a single JSON value","raw":""}` + "\n"
	// The hashes of wantData and wantRejects.
	wantManifest := manifestText("25cf31cadba6338e9780c707d34b8f4b0314ca2910ad7c1f8191eed848fcb58a", "4d79f89ccf7f0c8e2af4fa65ce126478b2780eb0e1fc20b47d88d18c66d5e0ce")
	published := with(map[string]string{"data.jsonl": wantData, "rejects.jsonl": wantRejects, "manifest.json": wantManifest})
	holds(t, dir, published)
	w.Abort()
	holds(t, dir, published)

	// What Commit wrote is accepted by the next run of the recipe.
	if err := prepare(dir); err != nil {
		t.Errorf("Open on the dataset just written: %v", err)
	}
	holds(t, dir, published)
}

func TestAbortRemovesOnlyWhatTheWriterCreated(t *testing.T) {
	dir := t.TempDir()
	// Two predictable names and one in the writer's own pattern: none is this writer's.
	before := with(map[string]string{
		".datagen-manifest.json.tmp":              "someone else's\n",
		".datagen-data.jsonl.tmp":                 "left by a killed run\n",
		".datagen-AAAAAAAAAAAAAAAAAAAAAAAAAA.tmp": "another run's, still being written\n",
	})
	seed(t, dir, before)

	w := fresh(t, dir)
	if got := names(t, dir); len(got) != len(before)+2 {
		t.Fatalf("with the writer open the directory holds %v", got)
	}
	w.Abort()
	holds(t, dir, before)
	if err := w.Commit(ctx, sampleManifest()); err == nil {
		t.Error("Commit after Abort did not fail")
	}
	holds(t, dir, before)

	// A Commit leaves them alone too.
	if err := fresh(t, dir).Commit(ctx, sampleManifest()); err != nil {
		t.Fatal(err)
	}
	maps.Copy(before, whole())
	holds(t, dir, before)
}

func TestAbortLeavesAStagingNameThatNowLeadsToAnotherFile(t *testing.T) {
	dir := t.TempDir()
	w := fresh(t, dir)
	if len(w.staged) != 2 {
		t.Fatalf("the writer staged %d files, want 2", len(w.staged))
	}
	// Another file takes the name of the first staged one before the cleanup runs. The writer's pin
	// is still open, so the new file cannot be given the identity of the one it replaces.
	taken := w.staged[0]
	if err := os.Remove(filepath.Join(dir, taken.name)); err != nil {
		t.Fatal(err)
	}
	seed(t, dir, map[string]string{taken.name: "someone else's file\n"})

	w.Abort()
	// The replacement is left, and the writer's other staged file is still removed.
	holds(t, dir, map[string]string{taken.name: "someone else's file\n"})
}

func TestAFailedClosePublishesNothing(t *testing.T) {
	dir := t.TempDir()
	seed(t, dir, bystanders())
	w := fresh(t, dir)
	refusal := errors.New("the write failed at close")
	real := closeFile
	closeFile = func(f *os.File) error {
		real(f)
		return refusal
	}
	t.Cleanup(func() { closeFile = real })
	if err := w.Commit(ctx, sampleManifest()); !errors.Is(err, refusal) {
		t.Fatalf("Commit = %v, want the close's error", err)
	}
	holds(t, dir, bystanders())
}

func TestAFailedPinLeavesNoStagedFile(t *testing.T) {
	dir := t.TempDir()
	seed(t, dir, bystanders())
	d := opened(t, dir)
	refusal := errors.New("the file cannot be read back")
	real := pinFile
	pinFile = func(*os.Root, string, *os.File) (*os.File, error) { return nil, refusal }
	t.Cleanup(func() { pinFile = real })
	if _, err := d.Create(); !errors.Is(err, refusal) {
		t.Fatalf("Create = %v, want the pin's error", err)
	}
	holds(t, dir, bystanders())
}

func TestAcceptRefusesTextThatIsNotJSON(t *testing.T) {
	w, err := opened(t, t.TempDir()).Create()
	if err != nil {
		t.Fatal(err)
	}
	defer w.Abort()
	if err := w.Accept(`{"a":`); err == nil {
		t.Error("Accept took a cut off object")
	}
}

func TestOpen(t *testing.T) {
	base := t.TempDir()
	nested := filepath.Join(base, "out dir", "run 1")
	if err := prepare(nested); err != nil {
		t.Fatal(err)
	}
	if got := names(t, nested); len(got) != 0 {
		t.Errorf("Open left %v behind", got)
	}
	file := filepath.Join(base, "a file")
	if err := os.WriteFile(file, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := prepare(file); err == nil {
		t.Error("Open accepted a file as the directory")
	}
	if err := prepare(filepath.Join(file, "below")); err == nil {
		t.Error("Open accepted a path below a file")
	}
	if got := read(t, base, "a file"); got != "x" {
		t.Errorf("the file changed to %q", got)
	}

	// Files under other names are no reason to refuse; nor is this recipe's dataset, complete or stopped halfway.
	for _, files := range []map[string]string{
		with(map[string]string{"data.json": "{}", "manifest.yaml": "a: 1\n"}),
		with(whole()),
		{"manifest.json": manifestText(newSHA, emptySHA)},
		{"manifest.json": manifestText(newSHA, emptySHA), "data.jsonl": "{\"new\":1}\n"},
	} {
		dir := t.TempDir()
		seed(t, dir, files)
		if err := prepare(dir); err != nil {
			t.Errorf("Open with %v: %v", names(t, dir), err)
		}
		holds(t, dir, files)
	}
}

func TestOpenFailsOnAFilesystemWithoutHardLinks(t *testing.T) {
	dir := t.TempDir()
	seed(t, dir, bystanders())
	refusal := errors.New("function not implemented")
	var asked [2]string
	links(t, func(_ *os.Root, oldname, newname string) error {
		asked = [2]string{oldname, newname}
		return &os.LinkError{Op: "link", Old: oldname, New: newname, Err: refusal}
	})
	err := prepare(dir)
	if want := "the output directory needs a filesystem with hard links: link " + asked[0] + " " + asked[1] + ": function not implemented"; err == nil || err.Error() != want {
		t.Errorf("Open = %v, want %q", err, want)
	}
	// Both names of the probe are temporary ones, and neither is left.
	for _, name := range asked {
		if !strings.HasPrefix(name, ".datagen-") || !strings.HasSuffix(name, ".tmp") {
			t.Errorf("the probe linked %q, want a temporary name", name)
		}
	}
	holds(t, dir, bystanders())
}

// refusedAtStartAndAtPublish checks a directory that became this one while a run was fetching: the next run is refused before its first model call, and the run that started while the directory was still empty is refused at its publish. Neither changes anything.
func refusedAtStartAndAtPublish(t *testing.T, dir string, early *Dir, want string) {
	t.Helper()
	before := map[string]string{}
	for _, name := range names(t, dir) {
		if info, err := os.Lstat(filepath.Join(dir, name)); err == nil && info.Mode().IsRegular() {
			before[name] = read(t, dir, name)
		}
	}
	all := names(t, dir)
	if err := prepare(dir); err == nil || err.Error() != want {
		t.Errorf("Open: err = %v, want %q", err, want)
	}
	if err := writer(t, early, `{"new":1}`).Commit(ctx, sampleManifest()); err == nil || err.Error() != want {
		t.Errorf("Commit: err = %v, want %q", err, want)
	}
	if got := names(t, dir); !reflect.DeepEqual(got, all) {
		t.Errorf("the directory changed from %v to %v", all, got)
	}
	for name, content := range before {
		if got := read(t, dir, name); got != content {
			t.Errorf("%s changed to %q", name, got)
		}
	}
}

func TestFilesWithoutOurManifestAreRefused(t *testing.T) {
	valid := manifestText(oldSHA, emptySHA)
	// change alters the valid manifest in exactly one place.
	change := func(old, replacement string) string {
		t.Helper()
		if strings.Count(valid, old) != 1 {
			t.Fatalf("%q is not in the manifest exactly once", old)
		}
		return strings.Replace(valid, old, replacement, 1)
	}
	const noManifest, notOurs = " without a datagen manifest.json", "manifest.json is not a datagen manifest"
	cases := []struct {
		name  string
		files map[string]string
		want  string
	}{
		{"data.jsonl alone", map[string]string{"data.jsonl": "{\"theirs\":1}\n"}, "data.jsonl" + noManifest},
		{"rejects.jsonl alone", map[string]string{"rejects.jsonl": "theirs\n"}, "rejects.jsonl" + noManifest},
		{"both without a manifest", map[string]string{"data.jsonl": "a\n", "rejects.jsonl": "b\n"}, "rejects.jsonl" + noManifest},
		// The very bytes this run is about to write, but with no manifest that says so.
		{"this dataset's files without their manifest", map[string]string{"data.jsonl": "{\"new\":1}\n", "rejects.jsonl": ""}, "rejects.jsonl" + noManifest},
		{"another tool's manifest", map[string]string{"manifest.json": `{"name":"A web app","start_url":"/"}`}, notOurs},
		{"another manifest beside data", map[string]string{"data.jsonl": "{\"old\":1}\n", "manifest.json": "{\"old\":true}\n"}, notOurs},
		{"an empty object", map[string]string{"manifest.json": `{}`}, notOurs},
		{"an empty file", map[string]string{"manifest.json": ``}, notOurs},
		{"a manifest without the file hashes", map[string]string{"manifest.json": strings.Replace(valid, oldSHA, "", 1)}, notOurs},
		// Each lacks one thing that every manifest of this tool has.
		{"a manifest of only the two file hashes", map[string]string{"manifest.json": `{"files":{"data.jsonl":{"sha256":"` + oldSHA + `"},"rejects.jsonl":{"sha256":"` + emptySHA + `"}}}`}, notOurs},
		{"the two file hashes beside the files they name", map[string]string{"data.jsonl": "{\"old\":1}\n", "rejects.jsonl": "", "manifest.json": `{"files":{"data.jsonl":{"sha256":"` + oldSHA + `"},"rejects.jsonl":{"sha256":"` + emptySHA + `"}}}`}, notOurs},
		{"a recipe hash that is too short", map[string]string{"manifest.json": change(recipeSHA, "aa11")}, notOurs},
		{"a recipe hash that is not hex", map[string]string{"manifest.json": change(recipeSHA, strings.Repeat("xy", 32))}, notOurs},
		{"a kind this tool does not write", map[string]string{"manifest.json": change(`"kind": "record"`, `"kind": "poem"`)}, notOurs},
		{"no kind", map[string]string{"manifest.json": change(`"kind": "record"`, `"kind": ""`)}, notOurs},
		{"no recipe name", map[string]string{"manifest.json": change(`"name": "postings"`, `"name": ""`)}, notOurs},
		{"no model id", map[string]string{"manifest.json": change(`"id": "gpt-oss-20b"`, `"id": ""`)}, notOurs},
		{"no endpoint", map[string]string{"manifest.json": change(`"endpoint": "http://127.0.0.1:8081/v1"`, `"endpoint": ""`)}, notOurs},
		{"no rejects hash", map[string]string{"manifest.json": change(emptySHA, "")}, notOurs},
		{"counts that do not add up", map[string]string{"manifest.json": change(`"records": 4`, `"records": 5`)}, notOurs},
		{"counts that add up with a negative one", map[string]string{"manifest.json": strings.Replace(change(`"accepted": 1`, `"accepted": 7`), `"rejected": 3`, `"rejected": -3`, 1)}, notOurs},
		{"a manifest with one more field", map[string]string{"manifest.json": strings.Replace(valid, `"seed": 7,`, `"seed": 7, "host": "pc",`, 1)}, notOurs},
		{"a manifest and more text", map[string]string{"manifest.json": valid + "{}"}, notOurs},
		{"a manifest larger than any of this tool's", map[string]string{"manifest.json": valid + strings.Repeat(" ", 1<<20)}, notOurs},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			// Opened while the directory was still empty, as by a run whose model calls took hours.
			early := opened(t, dir)
			seed(t, dir, with(tc.files))
			refusedAtStartAndAtPublish(t, dir, early, foreign(tc.want))
		})
	}
}

// errNetworkPath refuses a junction to a network path: the shell cannot work in one and would make it elsewhere.
var errNetworkPath = errors.New("no junction to a network path")

// junction makes name lead to the directory target. No path reaches the shell: mklink runs in the target's parent on two names from this file, and the junction is moved to its place.
func junction(target, name string) error {
	const made = "junction-in-the-making"
	dir := filepath.Dir(target)
	if strings.HasPrefix(dir, `\\`) {
		return errNetworkPath
	}
	// /d: no AutoRun command runs first and moves the shell elsewhere.
	cmd := exec.Command("cmd", "/d", "/c", "mklink", "/J", made, filepath.Base(target))
	cmd.Dir = dir
	if err := cmd.Run(); err != nil {
		return err
	}
	return os.Rename(filepath.Join(cmd.Dir, made), name)
}

func TestJunctionIsMadeUnderAFolderNamedWithAnAmpersand(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("the junction is the fallback on Windows only")
	}
	// The shell ends a command at "&" and fills in "%NAME%": the helper works only while no path reaches it.
	t.Setenv("DATAGEN_JUNCTION_TEST", "filled in")
	base := filepath.Join(t.TempDir(), "this & that %DATAGEN_JUNCTION_TEST%")
	// The link goes to another folder than its target's, as the callers place it.
	target, name := filepath.Join(base, "there", "target"), filepath.Join(base, "here", "link")
	if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(target, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(target, "inside.txt"), []byte("reached\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := junction(target, name); err != nil {
		t.Fatalf("junction: %v", err)
	}
	if data, err := os.ReadFile(filepath.Join(name, "inside.txt")); err != nil || string(data) != "reached\n" {
		t.Errorf("through the junction: %q, %v; want the file of its target", data, err)
	}
	// Moved to its place: nothing of the making is left beside the target.
	entries, err := os.ReadDir(filepath.Dir(target))
	if err != nil || len(entries) != 1 {
		t.Errorf("the target's folder holds %d entries (%v), want the target alone", len(entries), err)
	}
	for _, remote := range []string{`\\server\share\folder\target`, "//server/share/folder/target"} {
		if err := junction(remote, filepath.Join(base, "here", "remote")); !errors.Is(err, errNetworkPath) {
			t.Errorf("junction(%q) = %v, want the refusal of a network path", remote, err)
		}
	}
}

// plantLink makes name lead to target: a symbolic link, or for a directory a junction on Windows without that privilege.
func plantLink(t *testing.T, target, name string) {
	t.Helper()
	err := os.Symlink(target, name)
	if err == nil {
		return
	}
	if info, statErr := os.Stat(target); runtime.GOOS == "windows" && statErr == nil && info.IsDir() {
		if junction(target, name) == nil {
			return
		}
	}
	t.Skipf("no link to %s can be created here: %v", target, err)
}

// outsideTargets is a file and a directory outside the output directory, for links to point at.
func outsideTargets(t *testing.T) (file, dir string, check func()) {
	t.Helper()
	dir = t.TempDir()
	file = filepath.Join(dir, "precious.txt")
	if err := os.WriteFile(file, []byte("must stay\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return file, dir, func() {
		t.Helper()
		if got := names(t, dir); !reflect.DeepEqual(got, []string{"precious.txt"}) {
			t.Errorf("the link's target directory now holds %v", got)
		}
		if got := read(t, dir, "precious.txt"); got != "must stay\n" {
			t.Errorf("the link's target changed to %q", got)
		}
	}
}

func TestFinalNameThatIsNotARegularFileIsRefused(t *testing.T) {
	for _, name := range finalNames {
		want := name + " exists and is not a regular file"
		t.Run("a directory at "+name, func(t *testing.T) {
			dir := t.TempDir()
			early := opened(t, dir)
			// This run's own dataset, but for the one name.
			files := with(whole())
			delete(files, name)
			seed(t, dir, files)
			if err := os.Mkdir(filepath.Join(dir, name), 0o755); err != nil {
				t.Fatal(err)
			}
			refusedAtStartAndAtPublish(t, dir, early, want)
		})
		t.Run("a link to a file at "+name, func(t *testing.T) {
			dir := t.TempDir()
			file, _, check := outsideTargets(t)
			early := opened(t, dir)
			plantLink(t, file, filepath.Join(dir, name))
			refusedAtStartAndAtPublish(t, dir, early, want)
			check()
		})
		t.Run("a link to a directory at "+name, func(t *testing.T) {
			dir := t.TempDir()
			_, target, check := outsideTargets(t)
			early := opened(t, dir)
			plantLink(t, target, filepath.Join(dir, name))
			refusedAtStartAndAtPublish(t, dir, early, want)
			check()
		})
	}
}

func TestLinkAtAStagingNameNeverChangesItsTarget(t *testing.T) {
	// Predictable names, where a link can be planted before the run.
	stagingNames := []string{".datagen-data.jsonl.tmp", ".datagen-manifest.json.tmp", ".datagen-rejects.jsonl.tmp"}
	run := func(t *testing.T, target string, check func()) {
		dir := t.TempDir()
		for _, name := range stagingNames {
			plantLink(t, target, filepath.Join(dir, name))
		}
		if err := prepare(dir); err != nil {
			t.Fatal(err)
		}
		w := fresh(t, dir)
		if err := w.Reject(Reject{Index: 1, Filter: "schema", Reason: "r", Raw: "x"}); err != nil {
			t.Fatal(err)
		}
		if err := w.Commit(ctx, sampleManifest()); err != nil {
			t.Fatal(err)
		}
		check()
		fresh(t, dir).Abort()
		check()
		if got := names(t, dir); !reflect.DeepEqual(got, append(append([]string{}, stagingNames...), finalNames...)) {
			t.Errorf("the directory holds %v, want the three links and the dataset", got)
		}
		if got := read(t, dir, "data.jsonl"); got != "{\"new\":1}\n" {
			t.Errorf("data.jsonl = %q", got)
		}
	}
	t.Run("links to a file", func(t *testing.T) {
		file, _, check := outsideTargets(t)
		run(t, file, check)
	})
	t.Run("links to a directory", func(t *testing.T) {
		_, dir, check := outsideTargets(t)
		run(t, dir, check)
	})
}

func TestRerunOfACompleteDatasetWritesNothing(t *testing.T) {
	dir := t.TempDir()
	seed(t, dir, bystanders())
	if err := fresh(t, dir).Commit(ctx, sampleManifest()); err != nil {
		t.Fatal(err)
	}
	published := with(whole())
	holds(t, dir, published)
	before := identities(t, dir)

	// The same recipe with the same replies: every name is taken by the bytes this run would put there.
	for rerun := 1; rerun <= 2; rerun++ {
		if err := prepare(dir); err != nil {
			t.Fatalf("rerun %d: Open: %v", rerun, err)
		}
		if err := fresh(t, dir).Commit(ctx, sampleManifest()); err != nil {
			t.Fatalf("rerun %d: Commit: %v", rerun, err)
		}
		holds(t, dir, published)
		untouched(t, dir, before)
	}
}

func TestDirectoryThatHoldsAnotherDatasetIsRefused(t *testing.T) {
	// Each is the dataset of other replies to the same recipe, as complete as a publish left it.
	states := map[string]map[string]string{
		"a complete dataset":                earlier(),
		"only its manifest":                 {"manifest.json": manifestText(oldSHA, emptySHA)},
		"its manifest and data.jsonl":       {"manifest.json": manifestText(oldSHA, emptySHA), "data.jsonl": "{\"old\":1}\n"},
		"its manifest beside this run's":    {"manifest.json": manifestText(oldSHA, emptySHA), "data.jsonl": "{\"new\":1}\n", "rejects.jsonl": ""},
		"a manifest that differs by a byte": {"manifest.json": manifestText(newSHA, emptySHA) + "\n"},
	}
	for name, files := range states {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			before := with(files)
			seed(t, dir, before)
			if err := os.Mkdir(filepath.Join(dir, "a folder"), 0o755); err != nil {
				t.Fatal(err)
			}
			seen := identities(t, dir)
			// The recipe is the same, so the run starts; that its manifest differs is known when it is written.
			w := fresh(t, dir)
			if err := w.Commit(ctx, sampleManifest()); err == nil || err.Error() != notThisRuns {
				t.Errorf("Commit = %v, want %q", err, notThisRuns)
			}
			if err := os.Remove(filepath.Join(dir, "a folder")); err != nil {
				t.Errorf("the folder beside the dataset: %v", err)
			}
			delete(seen, "a folder")
			holds(t, dir, before)
			untouched(t, dir, seen)
		})
	}

	// Another recipe's dataset is known as such before the first model call.
	for name, files := range states {
		t.Run("of another recipe: "+name, func(t *testing.T) {
			dir := t.TempDir()
			early := opened(t, dir)
			before := with(files)
			before["manifest.json"] = strings.Replace(before["manifest.json"], recipeSHA, otherRecipeSHA, 1)
			seed(t, dir, before)
			refusedAtStartAndAtPublish(t, dir, early, anotherRecipes)
		})
	}
}

func TestSecondWriterOfAnotherDatasetIsRefused(t *testing.T) {
	dir := t.TempDir()
	d := opened(t, dir)
	first := writer(t, d, `{"first":1}`)
	// A second run starts while the first is still writing.
	second := writer(t, opened(t, dir), `{"second":1}`)
	if got := names(t, dir); len(got) != 4 {
		t.Fatalf("two open writers hold %v, want four temporary files", got)
	}
	if err := first.Commit(ctx, sampleManifest()); err != nil {
		t.Fatal(err)
	}
	firstWhole := map[string]string{"data.jsonl": "{\"first\":1}\n", "rejects.jsonl": "", "manifest.json": manifestText(firstSHA, emptySHA)}
	if got := len(names(t, dir)); got != 5 {
		t.Fatalf("after the first Commit the directory holds %d files, want the dataset and the second writer's two", got)
	}
	before := identities(t, dir)
	if err := second.Commit(ctx, sampleManifest()); err == nil || err.Error() != notThisRuns {
		t.Fatalf("the second Commit = %v, want %q", err, notThisRuns)
	}
	holds(t, dir, firstWhole)
	untouched(t, dir, map[string]os.FileInfo{"data.jsonl": before["data.jsonl"], "rejects.jsonl": before["rejects.jsonl"], "manifest.json": before["manifest.json"]})
}

func TestPublishThatStoppedIsFinishedByTheSameDatasetOnly(t *testing.T) {
	stops := []struct {
		name   string
		stopAt string            // the final name the publish stops at
		left   map[string]string // what it put in place before
	}{
		{"after the manifest", "data.jsonl", map[string]string{"manifest.json": manifestText(newSHA, emptySHA)}},
		{"after the manifest and data.jsonl", "rejects.jsonl", map[string]string{"manifest.json": manifestText(newSHA, emptySHA), "data.jsonl": "{\"new\":1}\n"}},
	}
	for _, stop := range stops {
		t.Run(stop.name, func(t *testing.T) {
			dir := t.TempDir()
			seed(t, dir, bystanders())
			early := opened(t, dir)
			heal := failLinkTo(t, stop.stopAt)
			err := fresh(t, dir).Commit(ctx, sampleManifest())
			if want := stop.stopAt + ": link a.tmp " + stop.stopAt + ": the disk gave out; the dataset is incomplete: run the same recipe again to finish it"; err == nil || err.Error() != want || !errors.Is(err, errDisk) {
				t.Fatalf("Commit = %v, want %q", err, want)
			}
			heal()
			left := with(stop.left)
			holds(t, dir, left)
			before := identities(t, dir)

			// Other replies to the same recipe, in a run that started before the stopped one or after it: refused.
			for _, d := range []*Dir{early, opened(t, dir)} {
				if err := writer(t, d, `{"old":1}`).Commit(ctx, sampleManifest()); err == nil || err.Error() != notThisRuns {
					t.Errorf("another dataset's Commit = %v, want %q", err, notThisRuns)
				}
				holds(t, dir, left)
			}
			// Another recipe: refused when it starts.
			if d, err := Open(dir, otherRecipeSHA); err == nil || err.Error() != anotherRecipes {
				if err == nil {
					d.Close()
				}
				t.Errorf("another recipe's Open = %v, want %q", err, anotherRecipes)
			}
			holds(t, dir, left)
			untouched(t, dir, before)

			// The same dataset finishes the publish, and the files that were there stay the files they were.
			if err := prepare(dir); err != nil {
				t.Fatalf("Open on the stopped publish: %v", err)
			}
			if err := fresh(t, dir).Commit(ctx, sampleManifest()); err != nil {
				t.Fatalf("Commit on the stopped publish: %v", err)
			}
			holds(t, dir, with(whole()))
			untouched(t, dir, before)
		})
	}
}

func TestLinkFailureAtTheManifestPutsNothingInPlace(t *testing.T) {
	dir := t.TempDir()
	seed(t, dir, bystanders())
	failLinkTo(t, "manifest.json")
	err := fresh(t, dir).Commit(ctx, sampleManifest())
	if want := "manifest.json: link a.tmp manifest.json: the disk gave out"; err == nil || err.Error() != want || !errors.Is(err, errDisk) {
		t.Fatalf("Commit = %v, want %q and no word of an incomplete dataset", err, want)
	}
	holds(t, dir, bystanders())
}

func TestFileChangedAfterItsManifestWasWrittenIsRefused(t *testing.T) {
	const added = "{\"added\":\"by hand\"}\n"
	cases := []struct {
		name   string
		before map[string]string // what the directory holds besides this dataset's manifest
		want   string            // the file the refusal names
		after  map[string]string // the same, after the refused run
	}{
		{"data.jsonl has a line more",
			map[string]string{"data.jsonl": "{\"new\":1}\n" + added, "rejects.jsonl": ""}, "data.jsonl", nil},
		{"data.jsonl is empty",
			map[string]string{"data.jsonl": "", "rejects.jsonl": ""}, "data.jsonl", nil},
		{"rejects.jsonl has a line",
			map[string]string{"data.jsonl": "{\"new\":1}\n", "rejects.jsonl": added}, "rejects.jsonl", nil},
		{"both changed",
			map[string]string{"data.jsonl": added, "rejects.jsonl": added}, "data.jsonl", nil},
		{"data.jsonl changed after a publish that stopped before rejects.jsonl",
			map[string]string{"data.jsonl": added}, "data.jsonl", nil},
		// The publish that stopped is finished up to the file that was changed: data.jsonl is put in place, as the manifest names it.
		{"rejects.jsonl changed and data.jsonl not there",
			map[string]string{"rejects.jsonl": added}, "rejects.jsonl", map[string]string{"data.jsonl": "{\"new\":1}\n", "rejects.jsonl": added}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			before := with(tc.before)
			before["manifest.json"] = manifestText(newSHA, emptySHA)
			seed(t, dir, before)
			seen := identities(t, dir)
			// The directory is accepted when the run starts: its manifest is this recipe's.
			if err := fresh(t, dir).Commit(ctx, sampleManifest()); err == nil || err.Error() != mismatch(tc.want) {
				t.Errorf("Commit = %v, want %q", err, mismatch(tc.want))
			}
			if tc.after != nil {
				before = with(tc.after)
				before["manifest.json"] = manifestText(newSHA, emptySHA)
			}
			holds(t, dir, before)
			untouched(t, dir, seen)
		})
	}
}

func TestNameThatAppearsBetweenTheDecisionAndTheLinkIsNeverOverwritten(t *testing.T) {
	ours := manifestText(newSHA, emptySHA)
	cases := []struct {
		name    string
		at      string // the final name something appears at, just before its link
		content string
		want    string            // the error, empty when the publish succeeds
		left    map[string]string // the directory afterwards
	}{
		{"a file that is no manifest", "manifest.json", "theirs\n", foreign("manifest.json is not a datagen manifest"),
			map[string]string{"manifest.json": "theirs\n"}},
		{"the manifest of another dataset", "manifest.json", manifestText(oldSHA, emptySHA), notThisRuns,
			map[string]string{"manifest.json": manifestText(oldSHA, emptySHA)}},
		{"the manifest of another recipe", "manifest.json", strings.Replace(ours, recipeSHA, otherRecipeSHA, 1), anotherRecipes,
			map[string]string{"manifest.json": strings.Replace(ours, recipeSHA, otherRecipeSHA, 1)}},
		// Another run of the same recipe, a moment ahead: its bytes are this run's.
		{"this dataset's manifest", "manifest.json", ours, "", whole()},
		{"another data.jsonl", "data.jsonl", "theirs\n", mismatch("data.jsonl"),
			map[string]string{"manifest.json": ours, "data.jsonl": "theirs\n"}},
		{"this dataset's data.jsonl", "data.jsonl", "{\"new\":1}\n", "", whole()},
		{"another rejects.jsonl", "rejects.jsonl", "theirs\n", mismatch("rejects.jsonl"),
			map[string]string{"manifest.json": ours, "data.jsonl": "{\"new\":1}\n", "rejects.jsonl": "theirs\n"}},
		{"this dataset's rejects.jsonl", "rejects.jsonl", "", "", whole()},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			seed(t, dir, bystanders())
			w := fresh(t, dir)
			var planted os.FileInfo
			beforeLinkTo(t, tc.at, func() {
				seed(t, dir, map[string]string{tc.at: tc.content})
				planted = identities(t, dir)[tc.at]
			})
			err := w.Commit(ctx, sampleManifest())
			if tc.want == "" && err != nil {
				t.Errorf("Commit = %v, want the publish to succeed beside the same bytes", err)
			}
			if tc.want != "" && (err == nil || err.Error() != tc.want) {
				t.Errorf("Commit = %v, want %q", err, tc.want)
			}
			if planted == nil {
				t.Fatal("the publish never linked to " + tc.at)
			}
			holds(t, dir, with(tc.left))
			untouched(t, dir, map[string]os.FileInfo{tc.at: planted})
		})
	}

	for _, name := range []string{"data.jsonl", "rejects.jsonl"} {
		t.Run("a directory at "+name, func(t *testing.T) {
			dir := t.TempDir()
			w := fresh(t, dir)
			beforeLinkTo(t, name, func() {
				if err := os.Mkdir(filepath.Join(dir, name), 0o755); err != nil {
					t.Error(err)
				}
			})
			if err, want := w.Commit(ctx, sampleManifest()), name+" exists and is not a regular file"; err == nil || err.Error() != want {
				t.Errorf("Commit = %v, want %q", err, want)
			}
			if info, err := os.Lstat(filepath.Join(dir, name)); err != nil || !info.IsDir() {
				t.Errorf("the directory at %s is gone: %v", name, err)
			}
			for _, left := range names(t, dir) {
				if strings.HasSuffix(left, ".tmp") {
					t.Errorf("a temporary file is left: %s", left)
				}
			}
		})
	}
}

// changedDuring is the refusal of a publish whose manifest was no longer its own once the files were in place.
const changedDuring = "manifest.json changed during the publish: the dataset must not be trusted; remove data.jsonl, rejects.jsonl and manifest.json and run again"

func TestManifestReplacedDuringThePublishIsNotReportedAsPublished(t *testing.T) {
	ours := manifestText(newSHA, emptySHA)
	// In each the manifest is this run's when the publish compares it, linked by this run or found there.
	states := []struct {
		name  string
		files map[string]string
	}{
		{"a fresh directory", nil},
		{"a publish that stopped after the manifest", map[string]string{"manifest.json": ours}},
		{"the complete dataset", whole()},
	}
	// What takes the manifest's place; every manifest here is one of this recipe, so only its bytes tell.
	replacements := []struct {
		name    string
		content string // empty: the manifest is removed
	}{
		{"the manifest of another dataset", manifestText(oldSHA, emptySHA)},
		{"nothing", ""},
	}
	for _, state := range states {
		for _, at := range []string{"data.jsonl", "rejects.jsonl"} {
			for _, replacement := range replacements {
				t.Run(state.name+", "+replacement.name+" before the link to "+at, func(t *testing.T) {
					dir := t.TempDir()
					seed(t, dir, with(state.files))
					w := fresh(t, dir)
					acted := false
					var planted os.FileInfo
					beforeLinkTo(t, at, func() {
						acted = true
						if err := os.Remove(filepath.Join(dir, "manifest.json")); err != nil {
							t.Fatal(err)
						}
						if replacement.content != "" {
							seed(t, dir, map[string]string{"manifest.json": replacement.content})
							planted = identities(t, dir)["manifest.json"]
						}
					})
					err := w.Commit(ctx, sampleManifest())
					if !acted {
						t.Fatal("the publish never linked to " + at)
					}
					if err == nil || err.Error() != changedDuring {
						t.Errorf("Commit = %v, want %q", err, changedDuring)
					}
					// Both JSONL files are in place, under a manifest that is not theirs: what replaced it is left as it is.
					left := with(map[string]string{"data.jsonl": "{\"new\":1}\n", "rejects.jsonl": ""})
					if replacement.content != "" {
						left["manifest.json"] = replacement.content
						untouched(t, dir, map[string]os.FileInfo{"manifest.json": planted})
					}
					holds(t, dir, left)
				})
			}
		}
	}

	t.Run("a directory at manifest.json", func(t *testing.T) {
		dir := t.TempDir()
		w := fresh(t, dir)
		path := filepath.Join(dir, "manifest.json")
		beforeLinkTo(t, "rejects.jsonl", func() {
			if err := os.Remove(path); err != nil {
				t.Fatal(err)
			}
			if err := os.Mkdir(path, 0o755); err != nil {
				t.Fatal(err)
			}
		})
		if err := w.Commit(ctx, sampleManifest()); err == nil || err.Error() != changedDuring {
			t.Errorf("Commit = %v, want %q", err, changedDuring)
		}
		if info, err := os.Lstat(path); err != nil || !info.IsDir() {
			t.Errorf("the directory at manifest.json is gone: %v", err)
		}
	})
}

func TestCancelBeforeTheFirstLinkPutsNothingInPlace(t *testing.T) {
	// Whether the first link would be the manifest's, a JSONL file's, or none at all.
	states := map[string]map[string]string{
		"an empty directory":     {},
		"a publish that stopped": {"manifest.json": manifestText(newSHA, emptySHA)},
		"the complete dataset":   whole(),
	}
	for name, files := range states {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			before := with(files)
			seed(t, dir, before)
			seen := identities(t, dir)
			linked := 0
			real := rootfile.Link
			links(t, func(root *os.Root, oldname, newname string) error {
				// The probe of Open links two temporary names; a publish links to a final one.
				if !strings.HasSuffix(newname, ".tmp") {
					linked++
				}
				return real(root, oldname, newname)
			})
			w := fresh(t, dir)
			cancelled, cancel := context.WithCancel(ctx)
			cancel()
			if err := w.Commit(cancelled, sampleManifest()); !errors.Is(err, context.Canceled) {
				t.Fatalf("Commit = %v, want context.Canceled", err)
			}
			if linked != 0 {
				t.Errorf("the cancelled Commit tried %d links", linked)
			}
			holds(t, dir, before)
			untouched(t, dir, seen)
		})
	}

	// A directory that would be refused is refused, cancelled or not: that is decided first.
	dir := t.TempDir()
	seed(t, dir, earlier())
	w := fresh(t, dir)
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if err := w.Commit(cancelled, sampleManifest()); err == nil || err.Error() != notThisRuns {
		t.Errorf("Commit = %v, want %q", err, notThisRuns)
	}
	holds(t, dir, earlier())
}

func TestWhatIsSwappedInAfterTheLookIsNotRead(t *testing.T) {
	// A publish beside its own complete dataset opens the three files to compare them, in this order.
	for nth, name := range []string{"manifest.json", "data.jsonl", "rejects.jsonl"} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			seed(t, dir, whole())
			d := opened(t, dir)
			w := writer(t, d, `{"new":1}`)
			// Another regular file with the very same bytes, there before the swap: it is the file that differs.
			other := filepath.Join(dir, "swapped in")
			if err := os.WriteFile(other, []byte(whole()[name]), 0o644); err != nil {
				t.Fatal(err)
			}
			var swapErr error
			opens := 0
			d.beforeOpen = func() {
				if opens++; opens == nth+1 {
					swapErr = os.Rename(other, filepath.Join(dir, name))
				}
			}
			err := w.Commit(ctx, sampleManifest())
			if swapErr != nil || opens < nth+1 {
				t.Fatalf("the test could not swap %s at open %d of %d: %v", name, nth+1, opens, swapErr)
			}
			if want := name + " exists and is not a regular file"; err == nil || err.Error() != want {
				t.Errorf("Commit = %v, want %q", err, want)
			}
			holds(t, dir, whole())
		})
	}
}

// The second writer's reject line, and its SHA-256 computed with sha256sum.
const (
	secondRejects    = `{"index":9,"filter":"schema","reason":"r","raw":"x"}` + "\n"
	secondRejectsSHA = "8a3f8baa856679036751996242e646033929210d758136841a92e6bf91ad00ef"
)

// together starts every Commit at the same moment and returns their errors.
func together(writers ...*Writer) []error {
	var (
		wg    sync.WaitGroup
		start = make(chan struct{})
		errs  = make([]error, len(writers))
	)
	for i, w := range writers {
		wg.Go(func() {
			<-start
			errs[i] = w.Commit(ctx, sampleManifest())
		})
	}
	close(start)
	wg.Wait()
	return errs
}

func TestWritersOfTheSameDatasetAtTheSameMomentAllSucceed(t *testing.T) {
	for _, n := range []int{2, 4} {
		for round := range 10 {
			dir := t.TempDir()
			seed(t, dir, bystanders())
			writers := make([]*Writer, n)
			for i := range writers {
				// One directory handle per writer, as separate runs have.
				writers[i] = fresh(t, dir)
			}
			for i, err := range together(writers...) {
				if err != nil {
					t.Fatalf("%d writers, round %d: Commit of writer %d: %v", n, round, i, err)
				}
			}
			holds(t, dir, with(whole()))
		}
	}
}

func TestWritersOfDifferentDatasetsAtTheSameMomentLeaveTheWinnersWhole(t *testing.T) {
	// The two datasets differ in every file: any mix is one run's manifest beside another's files.
	firstWhole := map[string]string{"data.jsonl": "{\"first\":1}\n", "rejects.jsonl": "", "manifest.json": manifestText(firstSHA, emptySHA)}
	secondWhole := map[string]string{"data.jsonl": "{\"second\":1}\n", "rejects.jsonl": secondRejects, "manifest.json": manifestText(secondSHA, secondRejectsSHA)}
	for round := range 10 {
		dir := t.TempDir()
		first := writer(t, opened(t, dir), `{"first":1}`)
		second := writer(t, opened(t, dir), `{"second":1}`)
		if err := second.Reject(Reject{Index: 9, Filter: "schema", Reason: "r", Raw: "x"}); err != nil {
			t.Fatal(err)
		}
		errs := together(first, second)
		// The manifest's link is the one step both want: whoever makes it publishes all three files, and the other touches nothing.
		winner, loser := firstWhole, errs[1]
		if errs[0] != nil {
			winner, loser = secondWhole, errs[0]
		}
		if (errs[0] == nil) == (errs[1] == nil) {
			t.Fatalf("round %d: Commit errors %v and %v, want exactly one writer to succeed", round, errs[0], errs[1])
		}
		if loser.Error() != notThisRuns {
			t.Fatalf("round %d: the other writer's error = %v, want %q", round, loser, notThisRuns)
		}
		holds(t, dir, winner)
		if t.Failed() {
			t.Fatalf("round %d: the directory is not the winner's dataset, whole", round)
		}
	}
}

func TestCommitLooksAtTheFinalManifestBytesFirst(t *testing.T) {
	dir := t.TempDir()
	w := writer(t, opened(t, dir), `{"new":1}`)
	var seen []byte
	w.CheckManifest = func(text []byte) error {
		seen = text
		return errors.New("the manifest holds a text it must not")
	}
	m := sampleManifest()
	err := w.Commit(context.Background(), m)
	if err == nil || err.Error() != "the manifest holds a text it must not" {
		t.Fatalf("error %v", err)
	}
	// What it saw is what would have been written, hashes of the files and all; nothing is in place.
	if !strings.Contains(string(seen), `"sha256": "`+newSHA+`"`) {
		t.Errorf("the manifest it saw lacks the hash of the data: %s", seen)
	}
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		t.Errorf("%s was left in the directory", e.Name())
	}
}
