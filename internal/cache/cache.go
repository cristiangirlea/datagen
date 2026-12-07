// Package cache stores each model reply under a hash of everything that shaped it.
package cache

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"

	"github.com/cristiangirlea/datagen/internal/rootfile"
)

// Bumping it invalidates every entry when the key or entry layout changes.
const formatVersion = 2

// Every byte of an 8 MiB response, the model call's limit, can take six in the entry ("<" is stored as <): 6 × 8 MiB, plus 1 KiB for the entry's other fields.
const maxEntryBytes = 6*(8<<20) + 1<<10

// Entry is what a record is rebuilt from.
type Entry struct {
	Content      string
	FinishReason string
}

// Pointers tell a missing field from an empty one: an entry with a field missing is not used.
type stored struct {
	V            *int    `json:"v"`
	Key          *string `json:"key"`
	Content      *string `json:"content"`
	FinishReason *string `json:"finish_reason"`
	ReplySHA256  *string `json:"reply_sha256"`
}

// Cache is safe for concurrent use, also by other processes: every key has its own file and the first writer wins.
type Cache struct {
	// Every file operation goes through the root, so a link planted in the cache cannot lead out of it.
	root *os.Root
	// beforeOpen is nil outside tests: a test changes what is at the name between the look and the open.
	beforeOpen func()
}

// Open creates the directory when it is missing and fails when it has no hard links, which Put publishes by; call Close when done.
func Open(dir string) (*Cache, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, err
	}
	if err := rootfile.ProbeLinks(root, "cache"); err != nil {
		root.Close()
		return nil, err
	}
	return &Cache{root: root}, nil
}

// Close releases the directory.
func (c *Cache) Close() error {
	return c.root.Close()
}

// Key hashes the endpoint, the model file hash and the request body exactly as it is sent.
func Key(endpoint, modelFileSHA256 string, request []byte) string {
	h := sha256.New()
	fmt.Fprintf(h, "datagen cache v%d\n", formatVersion)
	// Each part carries its length, so no two different inputs give the same bytes to hash.
	for _, part := range [][]byte{[]byte(endpoint), []byte(modelFileSHA256), request} {
		fmt.Fprintf(h, "%d:", len(part))
		h.Write(part)
		h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil))
}

// Get reports false when the cache has no entry for the key; one that is there and cannot be used is an error naming its file, since the cache repairs nothing.
func (c *Cache) Get(key string) (Entry, bool, error) {
	name := entryName(key)
	unusable := func(problem string, args ...any) (Entry, bool, error) {
		return Entry{}, false, fmt.Errorf("entry %s %s; remove it and run again", name, fmt.Sprintf(problem, args...))
	}
	file, err := rootfile.Open(c.root, name, c.beforeOpen)
	// Also when it was removed between the look and the open: there is no entry.
	if errors.Is(err, fs.ErrNotExist) {
		return Entry{}, false, nil
	}
	if errors.Is(err, rootfile.ErrNotRegular) {
		return unusable("is not a regular file")
	}
	if err != nil {
		return unusable("cannot be read: %v", err)
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, maxEntryBytes+1))
	if err != nil {
		return unusable("cannot be read: %v", err)
	}
	if len(data) > maxEntryBytes {
		return unusable("is larger than %d bytes", maxEntryBytes)
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var s stored
	if err := dec.Decode(&s); err != nil {
		return unusable(notAnEntry)
	}
	if _, err := dec.Token(); err != io.EOF {
		return unusable(notAnEntry)
	}
	// No reply has an empty finish reason, so no entry has one.
	if s.V == nil || s.Key == nil || s.Content == nil || s.FinishReason == nil || s.ReplySHA256 == nil || *s.V != formatVersion || *s.FinishReason == "" {
		return unusable(notAnEntry)
	}
	if *s.Key != key {
		return unusable("is the entry of another key")
	}
	e := Entry{Content: *s.Content, FinishReason: *s.FinishReason}
	if *s.ReplySHA256 != replyHash(e) {
		return unusable("does not match its digest")
	}
	return e, true, nil
}

const notAnEntry = "is not a datagen cache entry"

// Encode is the bytes of the file an entry is stored as: exactly what Put writes, so a caller can look at them first.
func Encode(key string, e Entry) ([]byte, error) {
	// Get would never return it.
	if e.FinishReason == "" {
		return nil, errors.New("entry has no finish reason")
	}
	version, digest := formatVersion, replyHash(e)
	data, err := json.Marshal(stored{V: &version, Key: &key, Content: &e.Content, FinishReason: &e.FinishReason, ReplySHA256: &digest})
	if err != nil {
		return nil, err
	}
	data = append(data, '\n')
	if len(data) > maxEntryBytes {
		return nil, fmt.Errorf("entry is larger than %d bytes", maxEntryBytes)
	}
	return data, nil
}

// Put returns the entry the cache holds for the key: the first one stored, so two writers of one key leave with the same reply.
// It removes nothing but its own temporary file: a name taken by something unusable is Get's error.
func (c *Cache) Put(key string, e Entry) (Entry, error) {
	data, err := Encode(key, e)
	if err != nil {
		return Entry{}, err
	}
	final := entryName(key)
	if err := c.root.MkdirAll(filepath.Dir(final), 0o755); err != nil {
		return Entry{}, err
	}
	// Same directory as the entry: a link across volumes would fail.
	tmp := filepath.Join(filepath.Dir(final), key+"."+rand.Text()+".tmp")
	pin, err := c.writeNew(tmp, data)
	if err != nil {
		return Entry{}, err
	}
	defer func() {
		rootfile.RemoveOwn(c.root, tmp, pin)
		pin.Close()
	}()
	// A link fails when the name exists, and the complete file appears at once: a killed run leaves no half entry.
	linkErr := rootfile.Link(c.root, tmp, final)
	if linkErr == nil {
		return e, nil
	}
	// What is at the name decides, whatever the link's own error says about it.
	stored, ok, err := c.Get(key)
	if err != nil {
		return Entry{}, err
	}
	if ok {
		return stored, nil
	}
	return Entry{}, linkErr
}

// syncFile, closeFile and pinFile are the file steps of a write; a test replaces one to fail it.
var (
	syncFile  = (*os.File).Sync
	closeFile = (*os.File).Close
	pinFile   = rootfile.Pin
)

// writeNew creates the file and returns a pin on it, which the removal of its name checks against.
func (c *Cache) writeNew(name string, data []byte) (*os.File, error) {
	file, err := c.root.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return nil, err
	}
	pin, err := pinFile(c.root, name, file)
	if err != nil {
		// The write handle still holds the file: it checks the removal instead.
		rootfile.RemoveOwn(c.root, name, file)
		file.Close()
		return nil, err
	}
	_, err = file.Write(data)
	if err == nil {
		err = syncFile(file)
	}
	if closeErr := closeFile(file); err == nil {
		err = closeErr
	}
	if err != nil {
		rootfile.RemoveOwn(c.root, name, pin)
		pin.Close()
		return nil, err
	}
	return pin, nil
}

// replyHash covers the finish reason and the content, each behind its length: neither can be altered alone, nor a byte moved from one to the other.
func replyHash(e Entry) string {
	h := sha256.New()
	for _, part := range []string{e.FinishReason, e.Content} {
		fmt.Fprintf(h, "%d:%s\n", len(part), part)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func entryName(key string) string {
	return filepath.Join(key[:2], key+".json")
}
