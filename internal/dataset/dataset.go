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
	"reflect"

	"github.com/cristiangirlea/datagen/internal/bridge"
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
	Recipe   RecipeInfo `json:"recipe"`
	Endpoint string     `json:"endpoint"`
	Model    ModelInfo  `json:"model"`
	Sampling Sampling   `json:"sampling"`
	Seed     int64      `json:"seed"`
	// Corpus is there for a qa recipe: other documents are another dataset.
	Corpus *CorpusInfo `json:"corpus,omitempty"`
	// Bridge is there for a qa recipe with a bridge member: the other dataset it would be without the signals.
	Bridge *BridgeInfo `json:"bridge,omitempty"`
	// Judge is there once the judge pass wrote the directory.
	Judge   *JudgeInfo   `json:"judge,omitempty"`
	Counts  Counts       `json:"counts"`
	Filters []FilterStat `json:"filters"`
	Files   Files        `json:"files"`
}

type CorpusInfo struct {
	SHA256    string `json:"sha256"`
	Documents int    `json:"documents"`
}

// BridgeInfo names the bridge and the two models it reported. A model is empty when no result of its task was needed: no answerable record is accepted, or fewer than two records are.
type BridgeInfo struct {
	Endpoint    string `json:"endpoint"`
	RerankModel string `json:"rerank_model"`
	EmbedModel  string `json:"embed_model"`
}

// JudgeInfo names the judge and the dataset it judged, by the hash of that dataset's manifest.
type JudgeInfo struct {
	Endpoint string    `json:"endpoint"`
	Model    ModelInfo `json:"model"`
	Sampling Sampling  `json:"sampling"`
	// InstructionsSHA256 is of the tool's own instructions and reply schemas: other ones give other verdicts. Empty in a dataset judged before it was recorded.
	InstructionsSHA256  string `json:"instructions_sha256"`
	InputManifestSHA256 string `json:"input_manifest_sha256"`
}

type RecipeInfo struct {
	SHA256 string `json:"sha256"`
	Name   string `json:"name"`
	Kind   string `json:"kind"`
}

type ModelInfo struct {
	ID         string `json:"id"`
	FileSHA256 string `json:"file_sha256"`
	Family     string `json:"family,omitempty"`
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

// Text is the bytes of manifest.json: the same manifest always gives the same ones, so a rerun and a later pass compare them.
func (m Manifest) Text() ([]byte, error) {
	var text bytes.Buffer
	enc := json.NewEncoder(&text)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(m); err != nil {
		return nil, err
	}
	return text.Bytes(), nil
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
	// JudgeReplies is there for a reject of the judge only: what it replied about each sampled document, in their order.
	JudgeReplies []string `json:"judge_replies,omitempty"`
}

// Expect is what the manifest of a dataset already in the directory must say for this run to be its own.
type Expect struct {
	// Recipe is the SHA-256 of the recipe being run.
	Recipe string
	// Corpus is the SHA-256 of the recipe's corpus file, empty when it has none.
	Corpus string
	// Judged is set by the judge pass, whose directory is not a generated one's.
	Judged bool
	// Judge is the judge and the input of that pass: a judged dataset of another judge or input is refused before any call, not at the publish.
	Judge *JudgeInfo
	// any is set by OpenComplete only: the directory is read whatever recipe, corpus or pass it is of.
	any bool
}

// Dir is the output directory, opened once for the whole run: every later step works in the directory that was checked, whatever the path leads to by then.
type Dir struct {
	// Every file operation goes through the root, so none can leave the output directory.
	root *os.Root
	want Expect
	// beforeOpen is nil outside tests: a test changes what is at a name between the look and the open.
	beforeOpen func()
}

// Open fails before any model call when the directory cannot take this recipe's dataset: it cannot be written, has no hard links, or holds another dataset or files this tool did not write. Call Close when done.
func Open(dir, recipeSHA256 string) (*Dir, error) {
	return OpenFor(dir, Expect{Recipe: recipeSHA256})
}

// OpenFor is Open for a run that has more to say about its dataset than the recipe's hash.
func OpenFor(dir string, want Expect) (*Dir, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, err
	}
	d := &Dir{root: root, want: want}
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
	switch {
	case m.Recipe.SHA256 != d.want.Recipe:
		return nil, another("is another recipe's")
	case m.Judge != nil && !d.want.Judged:
		return nil, another("is a judged dataset's")
	case m.Judge == nil && d.want.Judged:
		return nil, another("is a generated dataset's, not a judged one's")
	case m.Corpus != nil && m.Corpus.SHA256 != d.want.Corpus:
		return nil, another("is of another corpus")
	case d.want.Judge != nil && m.Judge != nil && m.Judge.InstructionsSHA256 != d.want.Judge.InstructionsSHA256:
		return nil, another("is of a judge with other instructions, from another version of datagen")
	case d.want.Judge != nil && !reflect.DeepEqual(m.Judge, d.want.Judge):
		return nil, another("is of another judge or of another input")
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
	// What every manifest of this tool has.
	ok := isSHA256(m.Recipe.SHA256) && m.Recipe.Name != "" &&
		m.Model.ID != "" && m.Endpoint != "" &&
		isSHA256(m.Files.Data.SHA256) && isSHA256(m.Files.Rejects.SHA256) &&
		m.Counts.Accepted >= 0 && m.Counts.Rejected >= 0 && m.Counts.Records == m.Counts.Accepted+m.Counts.Rejected
	// Only a qa dataset can have a corpus, a judge or bridge signals.
	switch m.Recipe.Kind {
	case "record", "task":
		ok = ok && m.Corpus == nil && m.Judge == nil && m.Bridge == nil
	case "qa":
		ok = ok && m.Corpus != nil && isSHA256(m.Corpus.SHA256) && m.Corpus.Documents >= 0 && m.Model.Family != "" &&
			(m.Bridge == nil || (m.Bridge.Endpoint != "" && validBridgeModel(m.Bridge.RerankModel) && validBridgeModel(m.Bridge.EmbedModel))) &&
			(m.Judge == nil || (m.Judge.Endpoint != "" && m.Judge.Model.ID != "" && m.Judge.Model.Family != "" &&
				(m.Judge.InstructionsSHA256 == "" || isSHA256(m.Judge.InstructionsSHA256)) && isSHA256(m.Judge.InputManifestSHA256)))
	default:
		ok = false
	}
	return m, ok
}

// validBridgeModel is a model name as the bridge client lets one into a result; empty is the name of a task that was not needed.
func validBridgeModel(name string) bool {
	return name == "" || bridge.ValidModel(name)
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
	// CheckManifest, when set, sees the final bytes of the manifest before anything is put in place; its error stops the publish.
	CheckManifest func(text []byte) error
}

type tmpFile struct {
	name string
	file *os.File
	// pin is open on the created file until Abort: the name is removed only while it still leads there.
	pin *os.File
	buf *bufio.Writer
	sum hash.Hash
}

// stage creates a file under a random name; the exclusive create never writes through a link planted at a name.
func (w *Writer) stage() (*tmpFile, error) {
	name := rootfile.TempName()
	file, err := w.dir.root.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return nil, err
	}
	pin, err := pinFile(w.dir.root, name, file)
	if err != nil {
		// The write handle still holds the file: it checks the removal instead.
		rootfile.RemoveOwn(w.dir.root, name, file)
		file.Close()
		return nil, err
	}
	sum := sha256.New()
	t := &tmpFile{name: name, file: file, pin: pin, buf: bufio.NewWriter(io.MultiWriter(file, sum)), sum: sum}
	w.staged = append(w.staged, t)
	return t, nil
}

// closeFile and pinFile are file steps of staging; a test replaces one to fail it.
var (
	closeFile = (*os.File).Close
	pinFile   = rootfile.Pin
)

// finish returns the SHA-256 of the bytes written.
func (t *tmpFile) finish() (string, error) {
	err := t.buf.Flush()
	if err == nil {
		err = t.file.Sync()
	}
	if closeErr := closeFile(t.file); err == nil {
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

// ParseReject reads a line of rejects.jsonl without its newline; ok only when the line is byte for byte what Reject writes for its values.
func ParseReject(line []byte) (r Reject, ok bool) {
	if err := json.Unmarshal(line, &r); err != nil {
		return Reject{}, false
	}
	var written bytes.Buffer
	enc := json.NewEncoder(&written)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(r); err != nil {
		return Reject{}, false
	}
	return r, bytes.Equal(bytes.TrimSuffix(written.Bytes(), []byte("\n")), line)
}

// Keep writes a line of another dataset's data.jsonl as it is, so a later pass leaves a kept record's bytes alone.
func (w *Writer) Keep(line []byte) error {
	if _, err := w.data.buf.Write(line); err != nil {
		return err
	}
	return w.data.buf.WriteByte('\n')
}

// CarryRejects copies another dataset's rejects.jsonl as it is; a later pass adds its own rejects after them.
func (w *Writer) CarryRejects(rejects io.Reader) error {
	_, err := io.Copy(w.rejects.buf, rejects)
	return err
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
	text, err := m.Text()
	if err != nil {
		return err
	}
	if w.CheckManifest != nil {
		if err := w.CheckManifest(text); err != nil {
			return err
		}
	}
	manifest, err := w.stage()
	if err != nil {
		return err
	}
	if _, err := manifest.buf.Write(text); err != nil {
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
	if found != nil && !bytes.Equal(found, text) {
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
			if !bytes.Equal(found, text) {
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
	return w.confirm(text)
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
		rootfile.RemoveOwn(w.dir.root, t.name, t.pin)
		t.pin.Close()
	}
}

// Input is a finished dataset directory that a later pass reads. Both JSONL files stay open from the check on: what is read is the file that was checked, whatever its name leads to by then.
type Input struct {
	// Manifest is the directory's own, ManifestText its bytes and ManifestSHA256 their hash.
	Manifest       Manifest
	ManifestText   []byte
	ManifestSHA256 string
	// Data and Rejects are the two files, each with the SHA-256 its manifest records.
	Data    *os.File
	Rejects *os.File
	// Directory identifies the actual opened directory, not its mutable name.
	Directory os.FileInfo
	// manifest is the file ManifestText was read from.
	manifest *os.File
}

// OpenInput refuses a directory that is not a complete generated dataset of this recipe. Nothing in it is written or created. Call Close when done.
func OpenInput(dir, recipeSHA256 string) (*Input, error) {
	return openInput(dir, Expect{Recipe: recipeSHA256})
}

// OpenJudged is OpenInput for the judged dataset of the input whose manifest.json has the SHA-256 inputManifestSHA256, by a judge with these instructions.
func OpenJudged(dir, recipeSHA256, inputManifestSHA256, instructionsSHA256 string) (*Input, error) {
	return openInput(dir, Expect{Recipe: recipeSHA256, Judged: true, Judge: &JudgeInfo{InputManifestSHA256: inputManifestSHA256, InstructionsSHA256: instructionsSHA256}})
}

// OpenComplete is OpenInput for a complete dataset of any recipe, generated or judged, by a judge with any instructions that are recorded. No recipe says here what the manifest must hold, so its bytes must be the ones this tool writes for its values.
func OpenComplete(dir string) (*Input, error) {
	return OpenCompleteContext(context.Background(), dir)
}

// OpenCompleteContext verifies a complete dataset with cancellable file hash scans.
func OpenCompleteContext(ctx context.Context, dir string) (*Input, error) {
	in, err := openInputContext(ctx, dir, Expect{any: true})
	if err != nil {
		return nil, err
	}
	// Such a manifest is whole, but it is not what this version writes, and what the judge was asked is not known.
	if in.Manifest.Judge != nil && in.Manifest.Judge.InstructionsSHA256 == "" {
		in.Close()
		return nil, errors.New("the judge's instructions are not recorded, as in earlier versions of datagen: judge the input again into a new directory")
	}
	// No recipe vouches for the two hashes that a recipe must state.
	what := ""
	switch {
	case !isSHA256(in.Manifest.Model.FileSHA256):
		what = "model"
	case in.Manifest.Judge != nil && !isSHA256(in.Manifest.Judge.Model.FileSHA256):
		what = "judge's model"
	}
	if what != "" {
		in.Close()
		return nil, fmt.Errorf("%s: the %s has no valid file_sha256", ManifestFile, what)
	}
	if text, err := in.Manifest.Text(); err != nil || !bytes.Equal(text, in.ManifestText) {
		in.Close()
		return nil, fmt.Errorf("%s is not, byte for byte, as this tool writes it: it was changed after it was written", ManifestFile)
	}
	return in, nil
}

func openInput(dir string, want Expect) (*Input, error) {
	return openInputContext(context.Background(), dir, want)
}

func openInputContext(ctx context.Context, dir string, want Expect) (*Input, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, err
	}
	// Only the open files are kept.
	defer root.Close()
	identity, err := root.Stat(".")
	if err != nil {
		return nil, err
	}
	d := &Dir{root: root, want: want}
	text, manifest, err := d.inputManifest()
	if err != nil {
		return nil, err
	}
	m, _ := ours(text)
	sum := sha256.Sum256(text)
	in := &Input{Manifest: m, ManifestText: text, ManifestSHA256: hex.EncodeToString(sum[:]), Directory: identity, manifest: manifest}
	if in.Data, err = d.open(DataFile); err == nil {
		in.Rejects, err = d.open(RejectsFile)
	}
	if errors.Is(err, fs.ErrNotExist) {
		err = errors.New("the dataset is incomplete: run its recipe again to finish it")
	}
	if err == nil {
		err = in.verifyContext(ctx)
	}
	if err != nil {
		in.Close()
		return nil, err
	}
	return in, nil
}

// inputManifest is the text of the manifest of the dataset the reader expects, and its file, still open.
func (d *Dir) inputManifest() ([]byte, *os.File, error) {
	file, err := d.open(ManifestFile)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil, fmt.Errorf("there is no %s: not a dataset directory", ManifestFile)
	}
	if err != nil {
		return nil, nil, err
	}
	text, err := manifestBytes(file)
	if err == nil {
		err = d.expected(text)
	}
	if err != nil {
		file.Close()
		return nil, nil, err
	}
	return text, file, nil
}

// manifestBytes reads the file from its first byte, and no further than it takes to see that it is no manifest.
func manifestBytes(file *os.File) ([]byte, error) {
	return io.ReadAll(io.NewSectionReader(file, 0, maxManifestBytes+1))
}

// expected is an error unless the text is the manifest of the dataset the reader expects.
func (d *Dir) expected(text []byte) error {
	m, ok := ours(text)
	switch {
	case !ok:
		return fmt.Errorf("%s is not a datagen manifest", ManifestFile)
	case d.want.any:
		return nil
	case m.Recipe.SHA256 != d.want.Recipe:
		return errors.New("the dataset is another recipe's: its manifest names another recipe hash")
	case m.Judge != nil && !d.want.Judged:
		return errors.New("the dataset is a judged one: judge the generated dataset")
	case m.Judge == nil && d.want.Judged:
		return errors.New("the dataset is a generated one, not a judged one")
	case d.want.Judged && m.Judge.InputManifestSHA256 != d.want.Judge.InputManifestSHA256:
		return errors.New("the judged dataset is of another input: its manifest names another input manifest")
	case d.want.Judged && m.Judge.InstructionsSHA256 != d.want.Judge.InstructionsSHA256:
		return errors.New("the judge had other instructions, from another version of datagen: judge the input again into a new directory")
	}
	return nil
}

// Checked reads one of the two files from its first byte, whatever was read before. Once it is read to its end, matches is an error unless those very bytes have the SHA-256 the manifest records: a caller that checks what it reads has checked the file the manifest names.
func (in *Input) Checked(name string) (r io.Reader, matches func() error) {
	file, want := in.Data, in.Manifest.Files.Data.SHA256
	if name == RejectsFile {
		file, want = in.Rejects, in.Manifest.Files.Rejects.SHA256
	}
	sum := sha256.New()
	// By offset: the file's position is left as it is.
	return io.TeeReader(io.NewSectionReader(file, 0, 1<<62), sum), func() error {
		if hex.EncodeToString(sum.Sum(nil)) != want {
			return fmt.Errorf("%s does not match its manifest: the dataset is incomplete or was changed after it was written", name)
		}
		return nil
	}
}

// Verify reads both files again, from their first byte: an error unless each still has the SHA-256 the manifest records.
func (in *Input) Verify() error {
	return in.verifyContext(context.Background())
}

type contextReader struct {
	ctx context.Context
	r   io.Reader
}

func (r contextReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	return r.r.Read(p)
}

func (in *Input) verifyContext(ctx context.Context) error {
	for _, name := range []string{DataFile, RejectsFile} {
		r, matches := in.Checked(name)
		if _, err := io.Copy(io.Discard, contextReader{ctx: ctx, r: r}); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if err := matches(); err != nil {
			return err
		}
	}
	return nil
}

// VerifyManifest reads manifest.json again: an error unless it still holds ManifestText. The files were checked against those bytes.
func (in *Input) VerifyManifest() error {
	text, err := manifestBytes(in.manifest)
	if err != nil {
		return fmt.Errorf("%s: %w", ManifestFile, err)
	}
	if !bytes.Equal(text, in.ManifestText) {
		return fmt.Errorf("%s was changed while the dataset was read", ManifestFile)
	}
	return nil
}

// Close releases the files.
func (in *Input) Close() {
	for _, file := range []*os.File{in.manifest, in.Data, in.Rejects} {
		if file != nil {
			file.Close()
		}
	}
}
