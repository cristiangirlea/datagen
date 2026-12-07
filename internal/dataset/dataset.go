// Package dataset writes the dataset directory: data.jsonl, rejects.jsonl and manifest.json.
package dataset

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"io/fs"
	"os"

	"github.com/cristiangirlea/datagen/internal/rootfile"
)

const (
	DataFile     = "data.jsonl"
	RejectsFile  = "rejects.jsonl"
	ManifestFile = "manifest.json"
)

const maxManifestBytes = 1 << 20

// elsewhere ends every refusal of a directory that holds something else.
const elsewhere = "; use a new directory, or remove " + DataFile + ", " + RejectsFile + " and " + ManifestFile

// Manifest holds only what a rerun reproduces: no times, hosts, paths or call counts.
type Manifest struct {
	Recipe   RecipeInfo   `json:"recipe"`
	Endpoint string       `json:"endpoint"`
	Model    ModelInfo    `json:"model"`
	Sampling Sampling     `json:"sampling"`
	Seed     int64        `json:"seed"`
	Counts   Counts       `json:"counts"`
	Filters  []FilterStat `json:"filters"`
	Files    Files        `json:"files"`
}

type RecipeInfo struct {
	SHA256 string `json:"sha256"`
	Name   string `json:"name"`
	Kind   string `json:"kind"`
}

type ModelInfo struct {
	ID         string `json:"id"`
	FileSHA256 string `json:"file_sha256"`
}

type Sampling struct {
	Temperature *float64 `json:"temperature,omitempty"`
	TopP        *float64 `json:"top_p,omitempty"`
	MaxTokens   int      `json:"max_tokens"`
}

type Counts struct {
	Records  int `json:"records"`
	Accepted int `json:"accepted"`
	Rejected int `json:"rejected"`
}

// FilterStat has a null rate when the filter checked nothing.
type FilterStat struct {
	Name           string   `json:"name"`
	Checked        int      `json:"checked"`
	Rejected       int      `json:"rejected"`
	AcceptanceRate *float64 `json:"acceptance_rate"`
}

// Files names the other two files by the hash of their bytes: the dataset is complete when both match.
type Files struct {
	Data    FileInfo `json:"data.jsonl"`
	Rejects FileInfo `json:"rejects.jsonl"`
}

type FileInfo struct {
	SHA256 string `json:"sha256"`
}

// NewFilterStat derives the rate from the counts.
func NewFilterStat(name string, checked, rejected int) FilterStat {
	stat := FilterStat{Name: name, Checked: checked, Rejected: rejected}
	if checked > 0 {
		rate := float64(checked-rejected) / float64(checked)
		stat.AcceptanceRate = &rate
	}
	return stat
}

// Reject is one line of rejects.jsonl.
type Reject struct {
	Index  int    `json:"index"`
	Filter string `json:"filter"`
	Reason string `json:"reason"`
	Raw    string `json:"raw"`
}

// Dir is the output directory, opened once for the whole run: every later step works in the directory that was checked, whatever the path leads to by then.
type Dir struct {
	// Every file operation goes through the root, so none can leave the output directory.
	root *os.Root
	// recipe is the SHA-256 of the recipe being run.
	recipe string
	// beforeOpen is nil outside tests: a test changes what is at a name between the look and the open.
	beforeOpen func()
}

// Open fails before any model call when the directory cannot take this recipe's dataset: it cannot be written, has no hard links, or holds another dataset or files this tool did not write. Call Close when done.
func Open(dir, recipeSHA256 string) (*Dir, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, err
	}
	d := &Dir{root: root, recipe: recipeSHA256}
	if _, err = d.manifest(); err == nil {
		err = rootfile.ProbeLinks(root, "output")
	}
	if err != nil {
		root.Close()
		return nil, err
	}
	return d, nil
}

// Close releases the directory.
func (d *Dir) Close() error {
	return d.root.Close()
}

// manifest returns the text of the manifest.json in the directory, nil when none of the three names is taken.
// It refuses what no publish of this recipe leaves: a name that is not a regular file, a JSONL file without a manifest, a manifest that is not this tool's or is another recipe's.
func (d *Dir) manifest() ([]byte, error) {
	last := ""
	for _, name := range []string{DataFile, RejectsFile, ManifestFile} {
		info, err := d.root.Lstat(name)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		if !info.Mode().IsRegular() {
			return nil, notRegular(name)
		}
		last = name
	}
	if last == "" {
		return nil, nil
	}
	if last != ManifestFile {
		return nil, fmt.Errorf("the directory holds files this tool did not write: %s without a datagen %s%s", last, ManifestFile, elsewhere)
	}
	file, err := d.open(ManifestFile)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	text, err := io.ReadAll(io.LimitReader(file, maxManifestBytes+1))
	if err != nil {
		return nil, err
	}
	m, ok := ours(text)
	if !ok {
		return nil, fmt.Errorf("the directory holds files this tool did not write: %s is not a datagen manifest%s", ManifestFile, elsewhere)
	}
	if m.Recipe.SHA256 != d.recipe {
		return nil, another("is another recipe's")
	}
	return text, nil
}

func notRegular(name string) error {
	return fmt.Errorf("%s exists and is not a regular file", name)
}

func another(why string) error {
	return fmt.Errorf("the directory holds another dataset: %s %s%s", ManifestFile, why, elsewhere)
}

// open opens a final name to read, only as the regular file that was looked at.
func (d *Dir) open(name string) (*os.File, error) {
	file, err := rootfile.Open(d.root, name, d.beforeOpen)
	if errors.Is(err, rootfile.ErrNotRegular) {
		return nil, notRegular(name)
	}
	return file, err
}

// ours reports whether the text reads strictly as a manifest this tool writes.
func ours(text []byte) (Manifest, bool) {
	var m Manifest
	if len(text) > maxManifestBytes {
		return m, false
	}
	dec := json.NewDecoder(bytes.NewReader(text))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return m, false
	}
	if _, err := dec.Token(); err != io.EOF {
		return m, false
	}
	// What every manifest of this tool has; "record" is the one kind it writes so far.
	ok := isSHA256(m.Recipe.SHA256) && m.Recipe.Kind == "record" && m.Recipe.Name != "" &&
		m.Model.ID != "" && m.Endpoint != "" &&
		isSHA256(m.Files.Data.SHA256) && isSHA256(m.Files.Rejects.SHA256) &&
		m.Counts.Accepted >= 0 && m.Counts.Rejected >= 0 && m.Counts.Records == m.Counts.Accepted+m.Counts.Rejected
	return m, ok
}

func isSHA256(s string) bool {
	sum, err := hex.DecodeString(s)
	return err == nil && len(sum) == sha256.Size
}

// Writer builds the three files under temporary names; only Commit puts anything at a final name.
type Writer struct {
	dir     *Dir
	data    *tmpFile
	rejects *tmpFile
	// staged is every file this writer created; Abort removes those and nothing else.
	staged []*tmpFile
	line   bytes.Buffer
	closed bool
}

type tmpFile struct {
	name string
	file *os.File
	buf  *bufio.Writer
	sum  hash.Hash
}

// stage creates a file under a random name; the exclusive create never writes through a link planted at a name.
func (w *Writer) stage() (*tmpFile, error) {
	name := rootfile.TempName()
	file, err := w.dir.root.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return nil, err
	}
	sum := sha256.New()
	t := &tmpFile{name: name, file: file, buf: bufio.NewWriter(io.MultiWriter(file, sum)), sum: sum}
	w.staged = append(w.staged, t)
	return t, nil
}

// finish returns the SHA-256 of the bytes written.
func (t *tmpFile) finish() (string, error) {
	err := t.buf.Flush()
	if err == nil {
		err = t.file.Sync()
	}
	if closeErr := t.file.Close(); err == nil {
		err = closeErr
	}
	return hex.EncodeToString(t.sum.Sum(nil)), err
}

// Create opens the temporary files; call Abort or Commit when done.
func (d *Dir) Create() (*Writer, error) {
	w := &Writer{dir: d}
	var err error
	if w.data, err = w.stage(); err == nil {
		w.rejects, err = w.stage()
	}
	if err != nil {
		w.Abort()
		return nil, err
	}
	return w, nil
}

// Accept writes the record on one line, keeping key order and number text.
func (w *Writer) Accept(content string) error {
	w.line.Reset()
	if err := json.Compact(&w.line, []byte(content)); err != nil {
		return errors.New("an accepted record is not valid JSON")
	}
	w.line.WriteByte('\n')
	_, err := w.data.buf.Write(w.line.Bytes())
	return err
}

// Reject keeps the model's text beside the filter and reason that refused it.
func (w *Writer) Reject(r Reject) error {
	enc := json.NewEncoder(w.rejects.buf)
	enc.SetEscapeHTML(false)
	return enc.Encode(r)
}

// Commit puts the files in place by hard links, the manifest first, and replaces nothing: a publish that stops between two of them leaves a directory the same recipe's next run finishes.
// A name that is taken must hold this very dataset already, and is left as it is.
func (w *Writer) Commit(ctx context.Context, m Manifest) (err error) {
	if w.closed {
		return errors.New("dataset writer is closed")
	}
	defer w.Abort()
	if m.Files.Data.SHA256, err = w.data.finish(); err != nil {
		return err
	}
	if m.Files.Rejects.SHA256, err = w.rejects.finish(); err != nil {
		return err
	}
	var text bytes.Buffer
	enc := json.NewEncoder(&text)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(m); err != nil {
		return err
	}
	manifest, err := w.stage()
	if err != nil {
		return err
	}
	if _, err := manifest.buf.Write(text.Bytes()); err != nil {
		return err
	}
	if _, err := manifest.finish(); err != nil {
		return err
	}
	// Decided only now: the new manifest and both hashes are known.
	found, err := w.dir.manifest()
	if err != nil {
		return err
	}
	if found != nil && !bytes.Equal(found, text.Bytes()) {
		return another("is not the one this run writes")
	}
	// The last point where a cancelled run stops with nothing put in place.
	if err := ctx.Err(); err != nil {
		return err
	}
	if found == nil {
		if linkErr := rootfile.Link(w.dir.root, manifest.name, ManifestFile); linkErr != nil {
			// What is at the name by now decides: another run of this recipe may be publishing at the same moment.
			if found, err = w.dir.manifest(); err != nil {
				return err
			}
			if found == nil {
				return fmt.Errorf("%s: %w", ManifestFile, linkErr)
			}
			if !bytes.Equal(found, text.Bytes()) {
				return another("is not the one this run writes")
			}
		}
	}
	if err := w.place(w.data, DataFile, m.Files.Data.SHA256); err != nil {
		return err
	}
	if err := w.place(w.rejects, RejectsFile, m.Files.Rejects.SHA256); err != nil {
		return err
	}
	return w.confirm(text.Bytes())
}

// confirm reads the manifest once more, after the links: the files in place are this dataset only under the manifest they were linked for.
func (w *Writer) confirm(text []byte) error {
	file, err := rootfile.Open(w.dir.root, ManifestFile, w.dir.beforeOpen)
	if err == nil {
		defer file.Close()
		var found []byte
		// One byte more than the manifest has, so a longer file differs.
		if found, err = io.ReadAll(io.LimitReader(file, int64(len(text))+1)); err == nil && bytes.Equal(found, text) {
			return nil
		}
	}
	// Gone, or no longer a regular file, is a change like other bytes are.
	if err != nil && !errors.Is(err, fs.ErrNotExist) && !errors.Is(err, rootfile.ErrNotRegular) {
		return err
	}
	return fmt.Errorf("%s changed during the publish: the dataset must not be trusted; remove %s, %s and %s and run again", ManifestFile, DataFile, RejectsFile, ManifestFile)
}

// place links a JSONL file to its final name, under the manifest that names its hash. A name that is taken is left as it is and must hold those bytes.
func (w *Writer) place(from *tmpFile, name, sum string) error {
	linkErr := rootfile.Link(w.dir.root, from.name, name)
	if linkErr == nil {
		return nil
	}
	// What is at the name decides, whatever the link's own error says about it.
	file, err := w.dir.open(name)
	if errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("%s: %w; the dataset is incomplete: run the same recipe again to finish it", name, linkErr)
	}
	if err != nil {
		return err
	}
	defer file.Close()
	there := sha256.New()
	if _, err := io.Copy(there, file); err != nil {
		return err
	}
	if hex.EncodeToString(there.Sum(nil)) != sum {
		return fmt.Errorf("%s does not match its manifest: it was changed after it was written; remove the dataset files and run again", name)
	}
	return nil
}

// Abort removes the temporary files this writer created and nothing else: what a Commit put in place has its own name.
func (w *Writer) Abort() {
	if w.closed {
		return
	}
	w.closed = true
	for _, t := range w.staged {
		t.file.Close()
		w.dir.root.Remove(t.name)
	}
}
