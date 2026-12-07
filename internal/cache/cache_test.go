package cache

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/cristiangirlea/datagen/internal/rootfile"
)

const (
	baseEndpoint = "http://127.0.0.1:8081/v1"
	baseFileHash = "0000000000000000000000000000000000000000000000000000000000000001"
	baseBody     = `{"model":"m","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Write a posting."}],"temperature":0.8,"top_p":0.95,"max_tokens":64,"seed":42,"response_format":{"type":"json_schema","json_schema":{"name":"n","strict":true,"schema":{"type":"object","properties":{"a":{"type":"string"}}}}},"chat_template_kwargs":{"enable_thinking":false}}`
)

func swap(t *testing.T, body, old, replacement string) string {
	t.Helper()
	if strings.Count(body, old) != 1 {
		t.Fatalf("%q is not in the body exactly once", old)
	}
	return strings.Replace(body, old, replacement, 1)
}

func open(t *testing.T, dir string) *Cache {
	t.Helper()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func TestKeyChangesWithEveryPart(t *testing.T) {
	base := Key(baseEndpoint, baseFileHash, []byte(baseBody))
	if len(base) != 64 || strings.Trim(base, "0123456789abcdef") != "" {
		t.Fatalf("key %q is not 64 lowercase hex characters", base)
	}
	key := func(body string) string { return Key(baseEndpoint, baseFileHash, []byte(body)) }
	variants := map[string]string{
		"endpoint":            Key("http://127.0.0.1:8082/v1", baseFileHash, []byte(baseBody)),
		"model file hash":     Key(baseEndpoint, "0000000000000000000000000000000000000000000000000000000000000002", []byte(baseBody)),
		"user message":        key(swap(t, baseBody, "Write a posting.", "Write a profile.")),
		"system message":      key(swap(t, baseBody, "Be brief.", "Be thorough.")),
		"schema":              key(swap(t, baseBody, `"a":{"type":"string"}`, `"a":{"type":"integer"}`)),
		"schema member order": key(swap(t, baseBody, `{"type":"object","properties":{"a":{"type":"string"}}}`, `{"properties":{"a":{"type":"string"}},"type":"object"}`)),
		"temperature":         key(swap(t, baseBody, `"temperature":0.8`, `"temperature":0.7`)),
		"top_p":               key(swap(t, baseBody, `"top_p":0.95`, `"top_p":0.9`)),
		"max_tokens":          key(swap(t, baseBody, `"max_tokens":64`, `"max_tokens":65`)),
		"seed":                key(swap(t, baseBody, `"seed":42`, `"seed":43`)),
		"model id":            key(swap(t, baseBody, `"model":"m"`, `"model":"m2"`)),
		"template kwargs":     key(swap(t, baseBody, `"enable_thinking":false`, `"enable_thinking":true`)),
		"order of messages": key(swap(t, baseBody, `{"role":"system","content":"Be brief."},{"role":"user","content":"Write a posting."}`,
			`{"role":"user","content":"Write a posting."},{"role":"system","content":"Be brief."}`)),
	}
	seen := map[string]string{base: "the base"}
	for part, key := range variants {
		if other, dup := seen[key]; dup {
			t.Errorf("changing the %s gives the same key as %s", part, other)
		}
		seen[key] = "changing the " + part
	}
}

// The digests are those of the bytes named in each case, computed with sha256sum.
func TestKeyIsTheHashOfTheBytesSent(t *testing.T) {
	cases := []struct {
		name                     string
		endpoint, fileHash, body string
		want                     string
	}{
		// "datagen cache v2\n24:http://127.0.0.1:8081/v1\n2:ab\n22:{"seed":7,"model":"m"}\n"
		{"a request", "http://127.0.0.1:8081/v1", "ab", `{"seed":7,"model":"m"}`, "00845d67204f9cdc8f1a3da27bafc058b741fd4931bd533cd766ff7a2ebe66c7"},
		// The same with the body's two members the other way round.
		{"its members in another order", "http://127.0.0.1:8081/v1", "ab", `{"model":"m","seed":7}`, "0d7414004b173a7a7702d75e8b8b9e817b335558945f08e609ca6f644bf240b6"},
		// "datagen cache v2\n1:a\n2:bc\n2:{}\n"
		{"a split of the same letters", "a", "bc", `{}`, "fd1d92c4e6aedc37ca90f778c427057bf91001ea67be0e3692a36191492c4b16"},
		// "datagen cache v2\n2:ab\n1:c\n2:{}\n"
		{"another split of them", "ab", "c", `{}`, "618aa1000c14aed148501804c57c732207d50f24269251e8da7fdddb92ec6d6e"},
	}
	for _, tc := range cases {
		if got := Key(tc.endpoint, tc.fileHash, []byte(tc.body)); got != tc.want {
			t.Errorf("%s: Key = %s, want %s", tc.name, got, tc.want)
		}
	}
}

const (
	testKey  = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
	otherKey = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef012345678a"
	// validEntry is the file of testKey for content {"a":1}; the hash is that of "4:stop\n7:{"a":1}\n", computed with sha256sum.
	validEntry = `{"v":2,"key":"` + testKey + `","content":"{\"a\":1}","finish_reason":"stop","reply_sha256":"280712f84edb02c7b4fcd2c4177ff5a350d4847340f886ce9f21c0a8ae07cb6f"}` + "\n"
)

func entryFile(dir, key string) string {
	return filepath.Join(dir, key[:2], key+".json")
}

func TestPutThenGet(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "made on open")
	c := open(t, dir)
	if entry, ok, err := c.Get(testKey); ok || err != nil {
		t.Fatalf("Get in an empty cache = %+v, %v, %v; want a miss", entry, ok, err)
	}
	stored, err := c.Put(testKey, Entry{Content: `{"a":1}`, FinishReason: "stop"})
	if err != nil {
		t.Fatal(err)
	}
	if stored != (Entry{Content: `{"a":1}`, FinishReason: "stop"}) {
		t.Errorf("Put returned %+v", stored)
	}
	got, ok, err := c.Get(testKey)
	if err != nil || !ok || got != (Entry{Content: `{"a":1}`, FinishReason: "stop"}) {
		t.Fatalf("Get = %+v, %v, %v", got, ok, err)
	}
	data, err := os.ReadFile(entryFile(dir, testKey))
	if err != nil {
		t.Fatalf("the entry is not at %s: %v", entryFile(dir, testKey), err)
	}
	if string(data) != validEntry {
		t.Errorf("entry file:\n got %q\nwant %q", data, validEntry)
	}
	names, err := os.ReadDir(filepath.Join(dir, "ab"))
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 1 {
		t.Errorf("%d files beside the entry, want only the entry (no temporary file left)", len(names)-1)
	}
}

// unusableMessage is the error for what lies at testKey's name, with the path as it is inside the cache.
func unusableMessage(problem string) string {
	return "entry " + filepath.Join("ab", testKey+".json") + " " + problem + "; remove it and run again"
}

// refused fails the test unless Get and Put both answer with the error for this problem.
func refused(t *testing.T, c *Cache, problem string) {
	t.Helper()
	want := unusableMessage(problem)
	if entry, ok, err := c.Get(testKey); ok || err == nil || err.Error() != want {
		t.Errorf("Get = %+v, %v, %v; want the error %q", entry, ok, err, want)
	}
	if stored, err := c.Put(testKey, Entry{Content: "new", FinishReason: "length"}); err == nil || err.Error() != want || stored != (Entry{}) {
		t.Errorf("Put = %+v, %v; want the error %q", stored, err, want)
	}
}

func TestUnusableEntryIsAnErrorAndIsLeftAsItIs(t *testing.T) {
	change := func(old, replacement string) string { return swap(t, validEntry, old, replacement) }
	const notAnEntry, anotherKey, digest = "is not a datagen cache entry", "is the entry of another key", "does not match its digest"
	unusable := map[string]struct{ content, problem string }{
		"empty file":          {"", notAnEntry},
		"cut off":             {`{"v":2,"key":"` + testKey + `","content":"{\"a\":`, notAnEntry},
		"not JSON":            {"\x00\x00\x00", notAnEntry},
		"another program's":   {"[general]\nname = notes\n", notAnEntry},
		"only a version":      {`{"v":2}`, notAnEntry},
		"no version":          {change(`"v":2,`, ``), notAnEntry},
		"another version":     {change(`"v":2,`, `"v":3,`), notAnEntry},
		"no key":              {change(`"key":"`+testKey+`",`, ``), notAnEntry},
		"copied from another": {change(`"key":"`+testKey+`"`, `"key":"`+otherKey+`"`), anotherKey},
		"no content":          {change(`"content":"{\"a\":1}",`, ``), notAnEntry},
		"altered content":     {change(`"content":"{\"a\":1}"`, `"content":"{\"a\":2}"`), digest},
		"no reply hash":       {change(`,"reply_sha256":"280712f84edb02c7b4fcd2c4177ff5a350d4847340f886ce9f21c0a8ae07cb6f"`, ``), notAnEntry},
		"no finish reason":    {change(`"finish_reason":"stop",`, ``), notAnEntry},
		"null finish reason":  {change(`"finish_reason":"stop"`, `"finish_reason":null`), notAnEntry},
		// The content and its place in the file are untouched: only a hash over both parts notices.
		"altered finish reason": {change(`"finish_reason":"stop"`, `"finish_reason":"length"`), digest},
		// The hash is the right one for these two parts, "0:\n7:{"a":1}\n": no reply has an empty finish reason.
		"empty finish reason": {`{"v":2,"key":"` + testKey + `","content":"{\"a\":1}","finish_reason":"","reply_sha256":"9b2b1c377918c8cc31f520b20eb8b02438fabf18253bc51fa0b231fe775aed9b"}` + "\n", notAnEntry},
		// The hash of the content alone, as the first layout stored it.
		"the first layout":   {`{"v":1,"key":"` + testKey + `","content":"{\"a\":1}","content_sha256":"015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862","finish_reason":"stop"}` + "\n", notAnEntry},
		"the content's hash": {change(`280712f84edb02c7b4fcd2c4177ff5a350d4847340f886ce9f21c0a8ae07cb6f`, `015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862`), digest},
		"unknown field":      {change(`"finish_reason":"stop"`, `"finish_reason":"stop","extra":1`), notAnEntry},
		"trailing data":      {validEntry + `{"v":2}`, notAnEntry},
		"wrong type":         {change(`"content":"{\"a\":1}"`, `"content":5`), notAnEntry},
		// Valid JSON all the way, one byte over the cap of 6 × 8 MiB + 1 KiB.
		"larger than the cap": {validEntry + strings.Repeat(" ", 50332672+1-len(validEntry)), "is larger than 50332672 bytes"},
	}
	for name, tc := range unusable {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			c := open(t, dir)
			plant(t, dir, testKey, tc.content)
			refused(t, c, tc.problem)
			// Neither call repairs, moves or removes what it found.
			file := entryFile(dir, testKey)
			if data, err := os.ReadFile(file); err != nil || string(data) != tc.content {
				t.Errorf("the file changed: %v, %.200q", err, data)
			}
			if got := listing(t, filepath.Dir(file)); !reflect.DeepEqual(got, []string{testKey + ".json"}) {
				t.Errorf("the bucket holds %v, want only the file: nothing set aside, no temporary file left", got)
			}

			// Once the file is removed, as the error says, the key is stored and read as ever.
			if err := os.Remove(file); err != nil {
				t.Fatal(err)
			}
			if stored, err := c.Put(testKey, Entry{Content: "new", FinishReason: "length"}); err != nil || stored != (Entry{Content: "new", FinishReason: "length"}) {
				t.Errorf("after the removal Put = %+v, %v", stored, err)
			}
			if got, ok, err := c.Get(testKey); err != nil || !ok || got != (Entry{Content: "new", FinishReason: "length"}) {
				t.Errorf("after the removal Get = %+v, %v, %v", got, ok, err)
			}
		})
	}

	// The text the cases above each change in one place is itself a hit, and so is one of exactly the cap.
	for name, content := range map[string]string{"the valid entry": validEntry, "an entry of exactly the cap": validEntry + strings.Repeat(" ", 50332672-len(validEntry))} {
		dir := t.TempDir()
		c := open(t, dir)
		plant(t, dir, testKey, content)
		if got, ok, err := c.Get(testKey); err != nil || !ok || got != (Entry{Content: `{"a":1}`, FinishReason: "stop"}) {
			t.Errorf("%s: Get = %+v, %v, %v", name, got, ok, err)
		}
	}
}

func TestConcurrentPutsOfDifferentKeys(t *testing.T) {
	c := open(t, t.TempDir())
	keys := []string{
		"aa00000000000000000000000000000000000000000000000000000000000001",
		"aa00000000000000000000000000000000000000000000000000000000000002",
		"aa00000000000000000000000000000000000000000000000000000000000003",
		"bb00000000000000000000000000000000000000000000000000000000000004",
	}
	var wg sync.WaitGroup
	errs := make([]error, len(keys))
	for i, key := range keys {
		wg.Go(func() { _, errs[i] = c.Put(key, Entry{Content: key, FinishReason: "stop"}) })
	}
	wg.Wait()
	for i, key := range keys {
		if errs[i] != nil {
			t.Errorf("Put %s: %v", key, errs[i])
		}
		if got, ok, err := c.Get(key); err != nil || !ok || got.Content != key {
			t.Errorf("Get %s = %+v, %v, %v", key, got, ok, err)
		}
	}
}

func TestTheFirstReplyOfAKeyStays(t *testing.T) {
	dir := t.TempDir()
	first, second := open(t, dir), open(t, dir)
	a, b := Entry{Content: `{"a":1}`, FinishReason: "stop"}, Entry{Content: `{"a":2}`, FinishReason: "length"}
	if got, err := first.Put(testKey, a); err != nil || got != a {
		t.Fatalf("the first Put = %+v, %v", got, err)
	}
	if got, err := second.Put(testKey, b); err != nil || got != a {
		t.Errorf("the second Put = %+v, %v; want the entry that was there, %+v", got, err, a)
	}
	for _, c := range []*Cache{first, second} {
		if got, ok, err := c.Get(testKey); err != nil || !ok || got != a {
			t.Errorf("Get = %+v, %v, %v; want %+v", got, ok, err, a)
		}
	}
	names, err := os.ReadDir(filepath.Join(dir, "ab"))
	if err != nil || len(names) != 1 {
		t.Errorf("the bucket holds %d files (%v), want only the entry", len(names), err)
	}
}

func TestWritersRacingOnOneAbsentKeyEndWithTheSameReply(t *testing.T) {
	replies := []Entry{
		{Content: `{"from":"first"}`, FinishReason: "stop"},
		{Content: `{"from":"second"}`, FinishReason: "length"},
		{Content: `{"from":"third"}`, FinishReason: "stop"},
	}
	late := Entry{Content: `{"from":"a later run"}`, FinishReason: "stop"}
	for _, n := range []int{2, 3} {
		dir := t.TempDir()
		// One cache per writer on one directory, as separate runs have.
		writers := make([]*Cache, n)
		for i := range writers {
			writers[i] = open(t, dir)
		}
		keys := make([]string, 40)
		for i := range keys {
			keys[i] = "cc" + strings.Repeat("0", 60) + string("0123456789"[i/10]) + string("0123456789"[i%10])
		}
		for _, key := range keys {
			var (
				wg    sync.WaitGroup
				start = make(chan struct{})
				got   = make([]Entry, n)
				errs  = make([]error, n)
			)
			for i := range writers {
				wg.Go(func() {
					<-start
					got[i], errs[i] = writers[i].Put(key, replies[i])
				})
			}
			close(start)
			wg.Wait()
			for i := range writers {
				if errs[i] != nil {
					t.Fatalf("%d writers, key %s: Put by writer %d: %v", n, key, i, errs[i])
				}
				if got[i] != got[0] {
					t.Fatalf("%d writers, key %s: the writers left with different replies: %+v", n, key, got)
				}
			}
			if !slices.Contains(replies[:n], got[0]) {
				t.Fatalf("%d writers, key %s: the reply %+v is no writer's", n, key, got[0])
			}
			// It never changes afterwards: not by a read, and not by a later writer with another reply.
			for i, c := range writers {
				if stored, err := c.Put(key, late); err != nil || stored != got[0] {
					t.Fatalf("%d writers, key %s: a later Put by writer %d = %+v, %v; want %+v", n, key, i, stored, err, got[0])
				}
				if later, ok, err := c.Get(key); err != nil || !ok || later != got[0] {
					t.Fatalf("%d writers, key %s: a later read by writer %d = %+v, %v, %v; want %+v", n, key, i, later, ok, err, got[0])
				}
			}
		}
		names, err := os.ReadDir(filepath.Join(dir, "cc"))
		if err != nil || len(names) != len(keys) {
			t.Errorf("%d writers: the bucket holds %d files (%v), want the %d entries and no temporary file", n, len(names), err, len(keys))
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

// swapIn puts another file at the name of the run's temporary file. The run still holds that file open, so the new one cannot be given its identity.
func swapIn(t *testing.T, path string) {
	t.Helper()
	if err := os.Remove(path); err != nil {
		t.Error(err)
		return
	}
	if err := os.WriteFile(path, []byte("someone else's file\n"), 0o644); err != nil {
		t.Error(err)
	}
}

func TestPutLeavesATemporaryNameThatNowLeadsToAnotherFile(t *testing.T) {
	dir := t.TempDir()
	c := open(t, dir)
	var tmp string
	refusal := errors.New("the disk gave out")
	links(t, func(_ *os.Root, oldname, newname string) error {
		tmp = filepath.Join(dir, oldname)
		swapIn(t, tmp)
		return &os.LinkError{Op: "link", Old: oldname, New: newname, Err: refusal}
	})
	if _, err := c.Put(testKey, Entry{Content: `{"a":1}`, FinishReason: "stop"}); !errors.Is(err, refusal) {
		t.Fatalf("Put = %v, want the link's error", err)
	}
	if data, err := os.ReadFile(tmp); err != nil || string(data) != "someone else's file\n" {
		t.Errorf("the file swapped in at the temporary name holds %q (%v)", data, err)
	}
	if _, err := os.Stat(entryFile(dir, testKey)); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("an entry was stored: %v", err)
	}
}

func TestAFailedWriteLeavesATemporaryNameThatNowLeadsToAnotherFile(t *testing.T) {
	dir := t.TempDir()
	c := open(t, dir)
	var tmp string
	refusal := errors.New("the disk gave out")
	real := syncFile
	syncFile = func(f *os.File) error {
		tmp = f.Name()
		if !filepath.IsAbs(tmp) {
			tmp = filepath.Join(dir, tmp)
		}
		swapIn(t, tmp)
		return refusal
	}
	t.Cleanup(func() { syncFile = real })
	if _, err := c.Put(testKey, Entry{Content: `{"a":1}`, FinishReason: "stop"}); !errors.Is(err, refusal) {
		t.Fatalf("Put = %v, want the sync's error", err)
	}
	if data, err := os.ReadFile(tmp); err != nil || string(data) != "someone else's file\n" {
		t.Errorf("the file swapped in at the temporary name holds %q (%v)", data, err)
	}
}

func TestAFailedWriteLeavesNoTemporaryFile(t *testing.T) {
	dir := t.TempDir()
	c := open(t, dir)
	refusal := errors.New("the disk gave out")
	real := syncFile
	syncFile = func(*os.File) error { return refusal }
	t.Cleanup(func() { syncFile = real })
	if _, err := c.Put(testKey, Entry{Content: `{"a":1}`, FinishReason: "stop"}); !errors.Is(err, refusal) {
		t.Fatalf("Put = %v, want the sync's error", err)
	}
	if names, err := os.ReadDir(filepath.Dir(entryFile(dir, testKey))); err != nil || len(names) != 0 {
		t.Errorf("the bucket holds %v (%v), want nothing", names, err)
	}
}

func TestAFailedCloseStoresNothing(t *testing.T) {
	dir := t.TempDir()
	c := open(t, dir)
	refusal := errors.New("the write failed at close")
	real := closeFile
	closeFile = func(f *os.File) error {
		real(f)
		return refusal
	}
	t.Cleanup(func() { closeFile = real })
	if _, err := c.Put(testKey, Entry{Content: `{"a":1}`, FinishReason: "stop"}); !errors.Is(err, refusal) {
		t.Fatalf("Put = %v, want the close's error", err)
	}
	if names, err := os.ReadDir(filepath.Dir(entryFile(dir, testKey))); err != nil || len(names) != 0 {
		t.Errorf("the bucket holds %v (%v), want nothing", names, err)
	}
}

func TestAFailedPinLeavesNoTemporaryFile(t *testing.T) {
	dir := t.TempDir()
	c := open(t, dir)
	refusal := errors.New("the file cannot be read back")
	real := pinFile
	pinFile = func(*os.Root, string, *os.File) (*os.File, error) { return nil, refusal }
	t.Cleanup(func() { pinFile = real })
	if _, err := c.Put(testKey, Entry{Content: `{"a":1}`, FinishReason: "stop"}); !errors.Is(err, refusal) {
		t.Fatalf("Put = %v, want the pin's error", err)
	}
	if names, err := os.ReadDir(filepath.Dir(entryFile(dir, testKey))); err != nil || len(names) != 0 {
		t.Errorf("the bucket holds %v (%v), want nothing", names, err)
	}
}

func TestOpenFailsOnAFilesystemWithoutHardLinks(t *testing.T) {
	dir := t.TempDir()
	refusal := errors.New("function not implemented")
	var asked [2]string
	links(t, func(_ *os.Root, oldname, newname string) error {
		asked = [2]string{oldname, newname}
		return &os.LinkError{Op: "link", Old: oldname, New: newname, Err: refusal}
	})
	c, err := Open(dir)
	if err == nil {
		c.Close()
	}
	if want := "the cache directory needs a filesystem with hard links: link " + asked[0] + " " + asked[1] + ": function not implemented"; err == nil || err.Error() != want {
		t.Errorf("Open = %v, want %q", err, want)
	}
	if got := listing(t, dir); len(got) != 0 {
		t.Errorf("the probe left %v in the cache", got)
	}
}

func TestPutFailsWithTheLinksErrorWhenTheNameStaysFree(t *testing.T) {
	dir := t.TempDir()
	c := open(t, dir)
	refusal := &os.LinkError{Op: "link", Old: "a.tmp", New: "a.json", Err: errors.New("the disk gave out")}
	links(t, func(*os.Root, string, string) error { return refusal })
	if stored, err := c.Put(testKey, Entry{Content: "new", FinishReason: "stop"}); err != error(refusal) || stored != (Entry{}) {
		t.Errorf("Put = %+v, %v; want the link's error", stored, err)
	}
	if got := listing(t, filepath.Join(dir, "ab")); len(got) != 0 {
		t.Errorf("the failed Put left %v in the bucket", got)
	}
}

func TestPutRefusesAnEntryWithoutAFinishReason(t *testing.T) {
	dir := t.TempDir()
	c := open(t, dir)
	if _, err := c.Put(testKey, Entry{Content: `{"a":1}`}); err == nil || err.Error() != "entry has no finish reason" {
		t.Errorf("Put = %v, want the entry refused: Get would never return it", err)
	}
	if got := listing(t, dir); len(got) != 0 {
		t.Errorf("the refused entry left %v in the cache", got)
	}
}

// plant puts text where the entry of the key belongs.
func plant(t *testing.T, dir, key, text string) {
	t.Helper()
	file := entryFile(dir, key)
	if err := os.MkdirAll(filepath.Dir(file), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestDirectoryAtAnEntryNameIsAnErrorAndIsNeverReadOrRemoved(t *testing.T) {
	// An empty directory is the one a plain remove would delete.
	for _, name := range []string{"an empty directory", "a directory that holds a file"} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			c := open(t, dir)
			file := entryFile(dir, testKey)
			if err := os.MkdirAll(file, 0o755); err != nil {
				t.Fatal(err)
			}
			inside := []string{}
			if name != "an empty directory" {
				if err := os.WriteFile(filepath.Join(file, "kept.txt"), []byte("must stay\n"), 0o644); err != nil {
					t.Fatal(err)
				}
				inside = []string{"kept.txt"}
			}
			refused(t, c, "is not a regular file")
			if info, err := os.Lstat(file); err != nil || !info.IsDir() {
				t.Fatalf("the directory is gone: %v", err)
			}
			if got := listing(t, file); !reflect.DeepEqual(got, inside) {
				t.Errorf("the directory holds %v, want %v", got, inside)
			}
			if got := listing(t, filepath.Dir(file)); !reflect.DeepEqual(got, []string{testKey + ".json"}) {
				t.Errorf("the bucket holds %v, want only the directory: no temporary file left", got)
			}
			// Another key of the same bucket is stored and read as ever.
			if _, err := c.Put(otherKey, Entry{Content: "new", FinishReason: "stop"}); err != nil {
				t.Errorf("Put of another key: %v", err)
			}
			if got, ok, err := c.Get(otherKey); err != nil || !ok || got.Content != "new" {
				t.Errorf("Get of another key = %+v, %v, %v", got, ok, err)
			}
		})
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

func TestFIFOAtAnEntryNameDoesNotBlock(t *testing.T) {
	dir := t.TempDir()
	c := open(t, dir)
	file := entryFile(dir, testKey)
	if err := os.MkdirAll(filepath.Dir(file), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := mkfifo(file); err != nil {
		t.Skipf("no FIFO can be made here: %v", err)
	}
	// Opening a FIFO to read waits for a writer that never comes.
	within(t, "Get or Put on a FIFO", func() { refused(t, c, "is not a regular file") })
	if info, err := os.Lstat(file); err != nil || info.Mode()&os.ModeNamedPipe == 0 {
		t.Errorf("the FIFO is gone: %v", err)
	}
	if got := listing(t, filepath.Dir(file)); !reflect.DeepEqual(got, []string{testKey + ".json"}) {
		t.Errorf("the bucket holds %v, want only the FIFO", got)
	}
}

func TestFIFOSwappedInAfterTheCheckDoesNotBlock(t *testing.T) {
	dir := t.TempDir()
	c := open(t, dir)
	file := entryFile(dir, testKey)
	plant(t, dir, testKey, validEntry)
	probe := filepath.Join(dir, "probe")
	if err := mkfifo(probe); err != nil {
		t.Skipf("no FIFO can be made here: %v", err)
	}
	if err := os.Remove(probe); err != nil {
		t.Fatal(err)
	}
	// The name was a regular file when it was looked at, and is a FIFO when it is opened.
	var swapErr error
	c.beforeOpen = func() {
		if swapErr = os.Remove(file); swapErr == nil {
			swapErr = mkfifo(file)
		}
	}
	within(t, "Get on a FIFO swapped in", func() {
		want := unusableMessage("is not a regular file")
		if entry, ok, err := c.Get(testKey); ok || err == nil || err.Error() != want {
			t.Errorf("Get = %+v, %v, %v; want the error %q", entry, ok, err, want)
		}
	})
	if swapErr != nil {
		t.Fatalf("the test could not swap the entry for a FIFO: %v", swapErr)
	}
	if info, err := os.Lstat(file); err != nil || info.Mode()&os.ModeNamedPipe == 0 {
		t.Errorf("the FIFO is gone: %v", err)
	}
}

func TestWhatIsOpenedIsCheckedNotOnlyWhatWasLookedAt(t *testing.T) {
	dir := t.TempDir()
	c := open(t, dir)
	file := entryFile(dir, testKey)
	plant(t, dir, testKey, validEntry)
	// The name was a regular file when it was looked at, and is a directory when it is opened.
	var swapErr error
	c.beforeOpen = func() {
		if swapErr = os.Remove(file); swapErr == nil {
			swapErr = os.Mkdir(file, 0o755)
		}
	}
	want := unusableMessage("is not a regular file")
	if entry, ok, err := c.Get(testKey); ok || err == nil || err.Error() != want {
		t.Errorf("Get = %+v, %v, %v; want the error %q", entry, ok, err, want)
	}
	if swapErr != nil {
		t.Fatalf("the test could not swap the entry for a directory: %v", swapErr)
	}

	// Another regular file, there before the swap and a valid entry of the key itself: it is not the file that was looked at.
	if err := os.Remove(file); err != nil {
		t.Fatal(err)
	}
	plant(t, dir, testKey, validEntry)
	other := filepath.Join(dir, "swapped in")
	if err := os.WriteFile(other, []byte(validEntry), 0o644); err != nil {
		t.Fatal(err)
	}
	c.beforeOpen = func() { swapErr = os.Rename(other, file) }
	if entry, ok, err := c.Get(testKey); ok || err == nil || err.Error() != want {
		t.Errorf("Get of another file swapped in = %+v, %v, %v; want the error %q", entry, ok, err, want)
	}
	if swapErr != nil {
		t.Fatalf("the test could not swap the entry for another file: %v", swapErr)
	}
	// Left alone, the file that was swapped in is the entry.
	c.beforeOpen = nil
	if entry, ok, err := c.Get(testKey); !ok || err != nil || entry != (Entry{Content: `{"a":1}`, FinishReason: "stop"}) {
		t.Errorf("Get afterwards = %+v, %v, %v; want the entry", entry, ok, err)
	}

	// An entry removed in that moment is simply not there.
	c.beforeOpen = func() { swapErr = os.Remove(file) }
	if entry, ok, err := c.Get(testKey); ok || err != nil {
		t.Errorf("Get of an entry removed meanwhile = %+v, %v, %v; want a miss", entry, ok, err)
	}
	if swapErr != nil {
		t.Fatalf("the test could not remove the entry: %v", swapErr)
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

// plantLink makes name lead to the directory target: a symbolic link, or a junction on Windows without that privilege.
func plantLink(t *testing.T, target, name string) {
	t.Helper()
	err := os.Symlink(target, name)
	if err == nil {
		return
	}
	if runtime.GOOS == "windows" {
		if junction(target, name) == nil {
			return
		}
	}
	t.Skipf("no link can be created here: %v", err)
}

func listing(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	names := []string{}
	for _, e := range entries {
		names = append(names, e.Name())
	}
	sort.Strings(names)
	return names
}

func TestBucketThatLeadsOutOfTheCacheIsNotFollowed(t *testing.T) {
	dir, outside := t.TempDir(), t.TempDir()
	// Outside the cache lies a file that would be a hit for testKey if the bucket were followed.
	planted := filepath.Join(outside, testKey+".json")
	if err := os.WriteFile(planted, []byte(validEntry), 0o644); err != nil {
		t.Fatal(err)
	}
	plantLink(t, outside, filepath.Join(dir, "ab"))
	if data, err := os.ReadFile(entryFile(dir, testKey)); err != nil || string(data) != validEntry {
		t.Fatalf("the link does not lead to the planted entry: %v", err)
	}
	c := open(t, dir)

	if entry, ok, err := c.Get(testKey); ok || err == nil || !strings.Contains(err.Error(), " cannot be read: ") {
		t.Errorf("Get through the link = %+v, %v, %v; want an error and nothing read", entry, ok, err)
	}
	if _, err := c.Put(testKey, Entry{Content: "new", FinishReason: "stop"}); err == nil {
		t.Error("Put through the link did not fail")
	}
	if _, err := c.Put(otherKey, Entry{Content: "new", FinishReason: "stop"}); err == nil {
		t.Error("Put of another key through the link did not fail")
	}
	if got := listing(t, outside); !reflect.DeepEqual(got, []string{testKey + ".json"}) {
		t.Errorf("the outside directory now holds %v", got)
	}
	if data, err := os.ReadFile(planted); err != nil || string(data) != validEntry {
		t.Errorf("the outside file changed: %v, %q", err, data)
	}
	// A bucket inside the cache still works beside it.
	inside := "cd" + testKey[2:]
	if _, err := c.Put(inside, Entry{Content: "new", FinishReason: "stop"}); err != nil {
		t.Errorf("Put into an ordinary bucket: %v", err)
	}
	if got, ok, err := c.Get(inside); err != nil || !ok || got.Content != "new" {
		t.Errorf("Get from an ordinary bucket = %+v, %v, %v", got, ok, err)
	}
}
