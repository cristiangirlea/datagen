package corpus

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

// marker stands for a document's text: no error may repeat it.
const marker = "HERON-MARKER-4412"

func TestParse(t *testing.T) {
	text := "\xef\xbb\xbf" + `{"id": "a", "text": "First."}` + "\r\n" + `{"text":"Second, with a \"quote\" and a tab\t.","id":"b c"}` + "\n" + `{"id":"\u0064","text":"Third, without a newline after it."}`
	c, err := Parse([]byte(text))
	if err != nil {
		t.Fatal(err)
	}
	want := []Document{{"a", "First."}, {"b c", "Second, with a \"quote\" and a tab\t."}, {"d", "Third, without a newline after it."}}
	if !reflect.DeepEqual(c.Documents, want) {
		t.Errorf("documents = %q, want %q", c.Documents, want)
	}
	sum := sha256.Sum256([]byte(text))
	if c.SHA256 != hex.EncodeToString(sum[:]) {
		t.Errorf("SHA256 = %s, want that of the file's bytes, byte order mark included", c.SHA256)
	}

	empty, err := Parse(nil)
	if err != nil || len(empty.Documents) != 0 {
		t.Errorf("an empty file: %v, %d documents; want none and no error", err, len(empty.Documents))
	}
}

func TestParseRefusesNamingTheLineAndNeverTheText(t *testing.T) {
	good := `{"id":"a","text":"Fine."}` + "\n"
	cases := []struct {
		name string
		line string
		want string
	}{
		{"an empty line", ``, "line 2 is empty"},
		{"a line of spaces", `   `, "line 2 is empty"},
		{"text that is no JSON", marker + ` is not JSON`, "line 2 is not one JSON object"},
		{"half an object", `{"id":"b","text":"` + marker, "line 2 is not one JSON object"},
		{"two values", `{"id":"b","text":"` + marker + `"} {}`, "line 2 is not one JSON object"},
		{"an array", `["b","` + marker + `"]`, "line 2 is not one JSON object"},
		{"a string", `"` + marker + `"`, "line 2 is not one JSON object"},
		{"one more member", `{"id":"b","text":"` + marker + `","title":"x"}`, "line 2 is not one JSON object"},
		{"a member named by the text", `{"id":"b","` + marker + `":"x"}`, "line 2 is not one JSON object"},
		{"no text", `{"id":"` + marker + `"}`, "line 2 is not one JSON object"},
		{"no id", `{"text":"` + marker + `"}`, "line 2 is not one JSON object"},
		{"a number as id", `{"id":7,"text":"` + marker + `"}`, "line 2 is not one JSON object"},
		{"a list as text", `{"id":"b","text":["` + marker + `"]}`, "line 2 is not one JSON object"},
		{"null as text", `{"id":"b","text":null}`, "line 2 is not one JSON object"},
		{"a member in capitals", `{"ID":"b","text":"` + marker + `"}`, "line 2 is not one JSON object"},
		{"the id twice", `{"id":"b","id":"c","text":"` + marker + `"}`, "line 2 is not one JSON object"},
		{"the text twice", `{"id":"b","text":"x","text":"` + marker + `"}`, "line 2 is not one JSON object"},
		{"an empty id", `{"id":"","text":"` + marker + `"}`, "line 2 has an empty id"},
		{"an empty text", `{"id":"b","text":""}`, "line 2 has an empty text"},
		{"an id that is too long", `{"id":"` + strings.Repeat("i", MaxIDBytes+1) + `","text":"` + marker + `"}`, "line 2 has an id longer than 256 bytes"},
		{"the id of an earlier line", `{"id":"a","text":"` + marker + `"}`, `line 2 has the id "a" of line 1`},
		{"bytes that are not UTF-8", `{"id":"b","text":"` + marker + "\xff\xfe" + `"}`, "line 2 is not valid UTF-8"},
		{"a line that is too long", `{"id":"b","text":"` + marker + strings.Repeat("x", MaxLineBytes) + `"}`, "line 2 is longer than 1048576 bytes"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse([]byte(good + tc.line + "\n" + good))
			if err == nil || !strings.HasPrefix(err.Error(), tc.want) {
				t.Fatalf("err = %v, want it to start with %q", err, tc.want)
			}
			if strings.Contains(err.Error(), marker) {
				t.Errorf("the error repeats the line's text: %v", err)
			}
		})
	}
}

func TestLongestLineAndMostDocumentsAreAccepted(t *testing.T) {
	line := `{"id":"a","text":"` + strings.Repeat("x", MaxLineBytes-len(`{"id":"a","text":""}`)) + `"}`
	if len(line) != MaxLineBytes {
		t.Fatalf("the line has %d bytes", len(line))
	}
	if _, err := Parse([]byte(line + "\n")); err != nil {
		t.Errorf("a line of exactly the limit: %v", err)
	}

	var b strings.Builder
	for i := range MaxDocuments {
		b.WriteString(`{"id":"`)
		b.WriteString(strings.Repeat("i", i%7+1))
		b.WriteString(hex.EncodeToString([]byte{byte(i >> 16), byte(i >> 8), byte(i)}))
		b.WriteString(`","text":"t"}` + "\n")
	}
	c, err := Parse([]byte(b.String()))
	if err != nil || len(c.Documents) != MaxDocuments {
		t.Fatalf("%d documents: %v, %d read", MaxDocuments, err, len(c.Documents))
	}
	b.WriteString(`{"id":"one more","text":"t"}` + "\n")
	if _, err := Parse([]byte(b.String())); err == nil || err.Error() != "more than 100000 documents" {
		t.Errorf("one document more: err = %v", err)
	}
}

func TestCheckPath(t *testing.T) {
	for _, path := range []string{"corpus.jsonl", "docs/corpus.jsonl", "a/b/c.jsonl", "..corpus.jsonl", "a..b/c", "with space/the corpus.jsonl"} {
		if err := CheckPath(path); err != nil {
			t.Errorf("CheckPath(%q) = %v, want it accepted", path, err)
		}
	}
	const inside, plain, relative = "corpus must stay inside the folder of the recipe file", "corpus must be a path with forward slashes", "corpus must be relative to the folder of the recipe file"
	cases := []struct {
		path string
		want string
	}{
		{"", "corpus is missing"},
		{"/etc/passwd", relative},
		{"/corpus.jsonl", relative},
		{"//server/share/corpus.jsonl", relative},
		{`\\server\share\corpus.jsonl`, plain},
		{`\\?\C:\corpus.jsonl`, plain},
		{`C:\corpus.jsonl`, plain},
		{"C:/corpus.jsonl", plain},
		{"C:corpus.jsonl", plain},
		{"corpus.jsonl:stream", plain},
		{`docs\corpus.jsonl`, plain},
		{`..\corpus.jsonl`, plain},
		{"corpus\x00.jsonl", plain},
		{"..", inside},
		{"../corpus.jsonl", inside},
		{"docs/../../corpus.jsonl", inside},
		{"docs/..", inside},
		{"./corpus.jsonl", inside},
		{"docs//corpus.jsonl", inside},
		{"docs/", inside},
		{strings.Repeat("a", MaxPathBytes+1), "corpus must be at most 1024 bytes"},
	}
	for _, tc := range cases {
		if err := CheckPath(tc.path); err == nil || !strings.HasPrefix(err.Error(), tc.want) {
			t.Errorf("CheckPath(%q) = %v, want an error starting with %q", tc.path, err, tc.want)
		}
	}
}

func write(t *testing.T, path, text string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
}

// loadFrom reads the corpus at path through a root of the folder, as the recipe's loader does.
func loadFrom(t *testing.T, folder, path string) (*Corpus, error) {
	t.Helper()
	root, err := os.OpenRoot(folder)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	return Load(root, path)
}

func TestLoadReadsOnlyInsideTheFolder(t *testing.T) {
	base := t.TempDir()
	folder, outside := filepath.Join(base, "recipes"), filepath.Join(base, "outside")
	write(t, filepath.Join(folder, "corpus.jsonl"), `{"id":"a","text":"Inside."}`+"\n")
	write(t, filepath.Join(folder, "docs", "more.jsonl"), `{"id":"b","text":"Deeper."}`+"\n")
	write(t, filepath.Join(outside, "secret.jsonl"), `{"id":"s","text":"`+marker+`"}`+"\n")

	for path, id := range map[string]string{"corpus.jsonl": "a", "docs/more.jsonl": "b"} {
		c, err := loadFrom(t, folder, path)
		if err != nil || len(c.Documents) != 1 || c.Documents[0].ID != id {
			t.Errorf("Load(%q) = %+v, %v", path, c, err)
		}
	}
	absolute := filepath.Join(outside, "secret.jsonl")
	for _, path := range []string{absolute, filepath.ToSlash(absolute), "../outside/secret.jsonl", "docs/../../outside/secret.jsonl", `..\outside\secret.jsonl`} {
		c, err := loadFrom(t, folder, path)
		if err == nil {
			t.Errorf("Load(%q) read %d documents from outside the folder", path, len(c.Documents))
		}
	}
	if _, err := loadFrom(t, folder, "missing.jsonl"); err == nil {
		t.Error("a missing file was read")
	}
	if _, err := loadFrom(t, folder, "docs"); err == nil || err.Error() != "is not a regular file" {
		t.Errorf("a directory as corpus: err = %v", err)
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
	write(t, filepath.Join(target, "inside.txt"), "reached\n")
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
func plantLink(t *testing.T, target, name string, directory bool) {
	t.Helper()
	err := os.Symlink(target, name)
	if err == nil {
		return
	}
	if runtime.GOOS == "windows" && directory && junction(target, name) == nil {
		return
	}
	t.Skipf("no link can be created here: %v", err)
}

func TestLoadFollowsNoLinkOutOfTheFolder(t *testing.T) {
	base := t.TempDir()
	folder, outside := filepath.Join(base, "recipes"), filepath.Join(base, "outside")
	write(t, filepath.Join(folder, "corpus.jsonl"), `{"id":"a","text":"Inside."}`+"\n")
	write(t, filepath.Join(outside, "secret.jsonl"), `{"id":"s","text":"`+marker+`"}`+"\n")

	t.Run("a folder that is a link", func(t *testing.T) {
		plantLink(t, outside, filepath.Join(folder, "linked"), true)
		c, err := loadFrom(t, folder, "linked/secret.jsonl")
		if err == nil {
			t.Fatalf("read %d documents through a link that leads out of the folder", len(c.Documents))
		}
		if strings.Contains(err.Error(), marker) {
			t.Errorf("the error repeats the text of the file outside: %v", err)
		}
	})
	t.Run("a file that is a link", func(t *testing.T) {
		plantLink(t, filepath.Join(outside, "secret.jsonl"), filepath.Join(folder, "linked.jsonl"), false)
		c, err := loadFrom(t, folder, "linked.jsonl")
		if err == nil {
			t.Fatalf("read %d documents through a link that leads out of the folder", len(c.Documents))
		}
		if strings.Contains(err.Error(), marker) {
			t.Errorf("the error repeats the text of the file outside: %v", err)
		}
	})
}
