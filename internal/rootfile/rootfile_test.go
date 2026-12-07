package rootfile

import (
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func openRoot(t *testing.T, dir string) *os.Root {
	t.Helper()
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { root.Close() })
	return root
}

func write(t *testing.T, path, text string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
}

// within fails the test when the call has not returned after ten seconds: it is waiting on something that never comes.
func within(t *testing.T, what string, call func()) {
	t.Helper()
	done := make(chan struct{})
	go func() {
		defer close(done)
		call()
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatalf("%s is still waiting after 10 seconds", what)
	}
}

func TestOpenReadsARegularFileAndNothingElse(t *testing.T) {
	dir := t.TempDir()
	root := openRoot(t, dir)
	write(t, filepath.Join(dir, "entry"), "kept\n")
	file, err := Open(root, "entry", nil)
	if err != nil {
		t.Fatal(err)
	}
	data, err := io.ReadAll(file)
	file.Close()
	if err != nil || string(data) != "kept\n" {
		t.Errorf("read %q, %v", data, err)
	}

	if _, err := Open(root, "missing", nil); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a name that is free: err = %v, want fs.ErrNotExist", err)
	}
	if err := os.Mkdir(filepath.Join(dir, "folder"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(root, "folder", nil); err != ErrNotRegular {
		t.Errorf("a directory: err = %v, want ErrNotRegular", err)
	}
	// A link to a regular file inside the directory is not followed.
	if err := os.Symlink("entry", filepath.Join(dir, "link")); err == nil {
		if _, err := Open(root, "link", nil); err != ErrNotRegular {
			t.Errorf("a link to a file: err = %v, want ErrNotRegular", err)
		}
	}
	if err := mkfifo(filepath.Join(dir, "fifo")); err == nil {
		// Opening a FIFO to read waits for a writer that never comes.
		within(t, "Open on a FIFO", func() {
			if _, err := Open(root, "fifo", nil); err != ErrNotRegular {
				t.Errorf("a FIFO: err = %v, want ErrNotRegular", err)
			}
		})
	}
}

func TestOpenRefusesWhatWasSwappedInAfterTheLook(t *testing.T) {
	// Each swap makes the name lead to something else between the look, which saw a regular file, and the open.
	swaps := []struct {
		name string
		swap func(dir, path string) error
		want error
	}{
		{"another regular file", func(dir, path string) error { return os.Rename(filepath.Join(dir, "other"), path) }, ErrNotRegular},
		{"a directory", func(dir, path string) error {
			if err := os.Remove(path); err != nil {
				return err
			}
			return os.Mkdir(path, 0o755)
		}, ErrNotRegular},
		{"a FIFO", func(dir, path string) error {
			if err := os.Remove(path); err != nil {
				return err
			}
			return mkfifo(path)
		}, ErrNotRegular},
		{"a link to another regular file", func(dir, path string) error {
			if err := os.Remove(path); err != nil {
				return err
			}
			return os.Symlink("other", path)
		}, ErrNotRegular},
		{"nothing", func(dir, path string) error { return os.Remove(path) }, fs.ErrNotExist},
	}
	for _, tc := range swaps {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			root := openRoot(t, dir)
			path := filepath.Join(dir, "entry")
			write(t, path, "looked at\n")
			// There before the swap, so it cannot be given the identity of the file it replaces.
			write(t, filepath.Join(dir, "other"), "swapped in\n")
			var swapErr error
			within(t, "Open on what was swapped in", func() {
				file, err := Open(root, "entry", func() { swapErr = tc.swap(dir, path) })
				if swapErr != nil {
					return
				}
				if file != nil {
					file.Close()
				}
				if !errors.Is(err, tc.want) {
					t.Errorf("err = %v, want %v", err, tc.want)
				}
			})
			if swapErr != nil {
				t.Skipf("this system cannot make the swap: %v", swapErr)
			}
		})
	}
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
	return out
}

func TestTempName(t *testing.T) {
	first, second := TempName(), TempName()
	// 26 characters of crypto/rand text between the prefix and the suffix.
	for _, name := range []string{first, second} {
		if !strings.HasPrefix(name, ".datagen-") || !strings.HasSuffix(name, ".tmp") || len(name) != len(".datagen-.tmp")+26 {
			t.Errorf("temporary name %q is not .datagen-<random>.tmp", name)
		}
	}
	if first == second {
		t.Errorf("two temporary names are both %q", first)
	}
}

func TestProbeLinks(t *testing.T) {
	dir := t.TempDir()
	root := openRoot(t, dir)
	write(t, filepath.Join(dir, "notes.txt"), "not ours\n")
	if err := ProbeLinks(root, "output"); err != nil {
		t.Fatalf("ProbeLinks in a temporary directory: %v", err)
	}
	if got := names(t, dir); len(got) != 1 || got[0] != "notes.txt" {
		t.Errorf("the probe left %v", got)
	}

	// A filesystem without hard links refuses the link; what it answers is kept in the error.
	refusal := errors.New("function not implemented")
	var linked [2]string
	real := Link
	Link = func(_ *os.Root, oldname, newname string) error {
		linked = [2]string{oldname, newname}
		return &os.LinkError{Op: "link", Old: oldname, New: newname, Err: refusal}
	}
	defer func() { Link = real }()
	err := ProbeLinks(root, "cache")
	if want := "the cache directory needs a filesystem with hard links: link " + linked[0] + " " + linked[1] + ": function not implemented"; err == nil || err.Error() != want || !errors.Is(err, refusal) {
		t.Errorf("ProbeLinks = %v, want %q", err, want)
	}
	if got := names(t, dir); len(got) != 1 || got[0] != "notes.txt" {
		t.Errorf("the failed probe left %v", got)
	}

	// A directory that takes no new file fails as itself, with no word of hard links.
	gone := t.TempDir()
	closed := openRoot(t, gone)
	closed.Close()
	if err := ProbeLinks(closed, "output"); err == nil || strings.Contains(err.Error(), "hard links") {
		t.Errorf("ProbeLinks on a closed root = %v, want the failure of the create", err)
	}
}

func TestProbeLinksRemovesOnlyWhatIsStillItsOwnFile(t *testing.T) {
	// Each case changes one of the probe's two names between its link and its cleanup.
	for which, name := range []string{"the name it created", "the name it linked"} {
		t.Run("another file at "+name, func(t *testing.T) {
			dir := t.TempDir()
			root := openRoot(t, dir)
			var linked [2]string
			var swapErr error
			real := Link
			Link = func(r *os.Root, oldname, newname string) error {
				if err := real(r, oldname, newname); err != nil {
					return err
				}
				linked = [2]string{oldname, newname}
				// The probe's file is still open, so the new file cannot be given its identity.
				if swapErr = os.Remove(filepath.Join(dir, linked[which])); swapErr == nil {
					swapErr = os.WriteFile(filepath.Join(dir, linked[which]), []byte("not the probe's\n"), 0o644)
				}
				return nil
			}
			defer func() { Link = real }()
			err := ProbeLinks(root, "output")
			if swapErr != nil || linked[which] == "" {
				t.Fatalf("the test could not swap a file in at %q: %v", linked[which], swapErr)
			}
			if want := linked[which] + " is no longer the file this run created; it is left as it is"; err == nil || err.Error() != want {
				t.Errorf("ProbeLinks = %v, want %q", err, want)
			}
			// The other name was still the probe's, and is removed.
			if got := names(t, dir); len(got) != 1 || got[0] != linked[which] {
				t.Fatalf("the probe left %v, want only %s", got, linked[which])
			}
			if data, err := os.ReadFile(filepath.Join(dir, linked[which])); err != nil || string(data) != "not the probe's\n" {
				t.Errorf("the file swapped in holds %q (%v)", data, err)
			}
		})
		t.Run("nothing at "+name, func(t *testing.T) {
			dir := t.TempDir()
			root := openRoot(t, dir)
			var linked [2]string
			var removeErr error
			real := Link
			Link = func(r *os.Root, oldname, newname string) error {
				if err := real(r, oldname, newname); err != nil {
					return err
				}
				linked = [2]string{oldname, newname}
				removeErr = os.Remove(filepath.Join(dir, linked[which]))
				return nil
			}
			defer func() { Link = real }()
			err := ProbeLinks(root, "output")
			if removeErr != nil || linked[which] == "" {
				t.Fatalf("the test could not remove %q: %v", linked[which], removeErr)
			}
			// A cleanup that fails is told, at the first name as at the second.
			if !errors.Is(err, fs.ErrNotExist) || !strings.Contains(err.Error(), linked[which]) {
				t.Errorf("ProbeLinks = %v, want fs.ErrNotExist naming %s", err, linked[which])
			}
			if got := names(t, dir); len(got) != 0 {
				t.Errorf("the probe left %v", got)
			}
		})
	}
}

func TestRemoveOwnLeavesALinkToItsFileUnderAnotherName(t *testing.T) {
	dir := t.TempDir()
	root := openRoot(t, dir)
	file, err := root.OpenFile("staged", os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	// The file moves away and a symbolic link to it takes its name: following the link would find the same file.
	if err := os.Rename(filepath.Join(dir, "staged"), filepath.Join(dir, "moved")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("moved", filepath.Join(dir, "staged")); err != nil {
		t.Skipf("symbolic links cannot be made here: %v", err)
	}
	if err := RemoveOwn(root, "staged", file); err == nil {
		t.Error("RemoveOwn removed a symbolic link that leads to its file")
	}
	if info, err := os.Lstat(filepath.Join(dir, "staged")); err != nil || info.Mode()&fs.ModeSymlink == 0 {
		t.Errorf("the symbolic link is gone or changed: %v, %v", info, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "moved")); err != nil {
		t.Errorf("the file itself: %v", err)
	}
}

func TestRemoveOwnWithAClosedHandleRemovesNothing(t *testing.T) {
	dir := t.TempDir()
	root := openRoot(t, dir)
	file, err := root.OpenFile("staged", os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	file.Close()
	if err := RemoveOwn(root, "staged", file); err == nil {
		t.Error("RemoveOwn with a closed handle did not fail")
	}
	if got := names(t, dir); len(got) != 1 || got[0] != "staged" {
		t.Errorf("the directory holds %v, want the file left", got)
	}
}

func TestPinRefusesAnotherFile(t *testing.T) {
	dir := t.TempDir()
	root := openRoot(t, dir)
	created, err := root.OpenFile("created", os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer created.Close()
	write(t, filepath.Join(dir, "other"), "someone else's\n")
	if pin, err := Pin(root, "other", created); err == nil {
		pin.Close()
		t.Error("Pin accepted a file that is not the one created")
	}
	pin, err := Pin(root, "created", created)
	if err != nil {
		t.Fatal(err)
	}
	pin.Close()
}
