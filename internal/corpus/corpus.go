// Package corpus reads the documents a qa recipe asks questions about; its errors name lines and ids, never a document's text.
package corpus

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"github.com/cristiangirlea/datagen/internal/rootfile"
	"github.com/cristiangirlea/datagen/internal/schema"
)

// The whole corpus is held in memory for the run, and every document goes into a prompt.
const (
	MaxFileBytes = 64 << 20
	MaxLineBytes = 1 << 20
	MaxDocuments = 100_000
	MaxIDBytes   = 256
	MaxPathBytes = 1024
)

// Document is one line of the corpus file.
type Document struct {
	ID   string
	Text string
}

// Corpus is a validated corpus file.
type Corpus struct {
	Documents []Document
	// SHA256 is of the file's bytes, as the manifest records it.
	SHA256 string
}

// CheckPath refuses, by its text alone, a path that could name anything outside the recipe's folder on any system.
func CheckPath(path string) error {
	switch {
	case path == "":
		return errors.New("corpus is missing")
	case len(path) > MaxPathBytes:
		return fmt.Errorf("corpus must be at most %d bytes", MaxPathBytes)
	// A colon is a drive or a stream on Windows, a backslash its separator: neither is read differently per system here.
	case strings.ContainsAny(path, "\\:") || strings.ContainsRune(path, 0):
		return errors.New("corpus must be a path with forward slashes, without a drive, a volume or a backslash")
	case strings.HasPrefix(path, "/"):
		return errors.New("corpus must be relative to the folder of the recipe file")
	}
	for element := range strings.SplitSeq(path, "/") {
		if element == "" || element == "." || element == ".." {
			return errors.New(`corpus must stay inside the folder of the recipe file: no empty, "." or ".." element`)
		}
	}
	return nil
}

// Load reads the corpus at path inside root, the folder its recipe was read from: no link on the way leads out of it.
func Load(root *os.Root, path string) (*Corpus, error) {
	if err := CheckPath(path); err != nil {
		return nil, err
	}
	file, err := rootfile.Open(root, filepath.FromSlash(path), nil)
	if errors.Is(err, rootfile.ErrNotRegular) {
		return nil, errors.New("is not a regular file")
	}
	if err != nil {
		return nil, err
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, MaxFileBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > MaxFileBytes {
		return nil, fmt.Errorf("is larger than %d bytes", MaxFileBytes)
	}
	return Parse(data)
}

// Parse reads JSONL: on every line one object with exactly the members "id" and "text".
func Parse(data []byte) (*Corpus, error) {
	sum := sha256.Sum256(data)
	c := &Corpus{SHA256: hex.EncodeToString(sum[:])}
	// Editors on Windows add a byte order mark and end lines with a carriage return.
	rest := bytes.TrimPrefix(data, []byte("\xef\xbb\xbf"))
	lines := map[string]int{}
	for number := 1; len(rest) > 0; number++ {
		var line []byte
		line, rest, _ = bytes.Cut(rest, []byte("\n"))
		line = bytes.TrimSuffix(line, []byte("\r"))
		if len(line) > MaxLineBytes {
			return nil, fmt.Errorf("line %d is longer than %d bytes", number, MaxLineBytes)
		}
		if len(c.Documents) == MaxDocuments {
			return nil, fmt.Errorf("more than %d documents", MaxDocuments)
		}
		doc, err := parseLine(line)
		if err != nil {
			return nil, fmt.Errorf("line %d %w", number, err)
		}
		if first, seen := lines[doc.ID]; seen {
			return nil, fmt.Errorf("line %d has the id %q of line %d", number, doc.ID, first)
		}
		lines[doc.ID] = number
		c.Documents = append(c.Documents, doc)
	}
	return c, nil
}

// One wording for every malformed line: a decoder's message would quote the line.
var errShape = errors.New(`is not one JSON object with exactly the members "id" and "text", both strings`)

func parseLine(line []byte) (Document, error) {
	if len(bytes.TrimSpace(line)) == 0 {
		return Document{}, errors.New("is empty")
	}
	// The decoder would replace a broken sequence, and the text would no longer be the file's.
	if !utf8.Valid(line) {
		return Document{}, errors.New("is not valid UTF-8")
	}
	shape := func(path []schema.Step, first []byte) error {
		switch len(path) {
		case 0:
			if first[0] != '{' {
				return errShape
			}
		case 1:
			if name := string(path[0].Name); (name != "id" && name != "text") || first[0] != '"' {
				return errShape
			}
		default:
			return errShape
		}
		return nil
	}
	// Also refuses a member that appears twice.
	if err := schema.Scan(line, shape); err != nil {
		return Document{}, errShape
	}
	var found struct {
		ID   *string `json:"id"`
		Text *string `json:"text"`
	}
	if err := json.Unmarshal(line, &found); err != nil || found.ID == nil || found.Text == nil {
		return Document{}, errShape
	}
	switch {
	case *found.ID == "":
		return Document{}, errors.New("has an empty id")
	case len(*found.ID) > MaxIDBytes:
		return Document{}, fmt.Errorf("has an id longer than %d bytes", MaxIDBytes)
	case *found.Text == "":
		return Document{}, errors.New("has an empty text")
	}
	return Document{ID: *found.ID, Text: *found.Text}, nil
}
