package runner

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"slices"

	"github.com/cristiangirlea/datagen/internal/dataset"
	"github.com/cristiangirlea/datagen/internal/filter"
	"github.com/cristiangirlea/datagen/internal/recipe"
)

// CalibrateOptions is one calibration: the labels in Labels against the generated dataset in In, and against the judged dataset of In in Judged when that is set.
type CalibrateOptions struct {
	Recipe string
	In     string
	Labels string
	Judged string
}

// Label is one line of the labels file, written by hand about one record of data.jsonl.
type Label struct {
	Index int
	// Grounded is true when the record is what it claims: its document supports its answer, or none of its documents answers an unanswerable question.
	Grounded bool
	// DuplicateOf is the earlier record that asks the same thing, nil when none does.
	DuplicateOf *int
}

// Confusion is what a filter rejects of the labelled records it applies to, against the labels: Right were bad, Wrong were not, and Missed are bad records it keeps.
type Confusion struct {
	Rejected, Right, Wrong, Missed int
}

// Precision is the share of the rejected records that were bad; nil when nothing is rejected.
func (c Confusion) Precision() *float64 {
	return share(c.Right, c.Rejected)
}

// Recall is the share of the bad records that are rejected; nil when none is bad.
func (c Confusion) Recall() *float64 {
	return share(c.Right, c.Right+c.Missed)
}

func share(part, whole int) *float64 {
	if whole == 0 {
		return nil
	}
	v := float64(part) / float64(whole)
	return &v
}

// Cut is one cut-off of a filter on one of the bridge's numbers, and what it rejects.
type Cut struct {
	Cutoff float64
	Confusion
}

// Sweep is a filter on one of the bridge's numbers at each cut-off the labelled records give: each value one of them carries.
type Sweep struct {
	// Records is the labelled records the filter applies to and Bad how many of them the labels call bad. Unscored is those without the number: the filter keeps them at every cut-off, so a bad one is missed at every cut-off.
	Records, Bad, Unscored int
	Cuts                   []Cut
}

// Calibration is the labels' counts and what each filter would reject of the labelled records.
type Calibration struct {
	Labels, Answerable, NotGrounded, Duplicates int
	// Grounding keeps an answerable record whose rerank_score is at least the cut-off; a bad record is one not grounded.
	Grounding Sweep
	// Dedup keeps a record whose nearest_similarity is below the cut-off; a bad record is one with a duplicate_of.
	Dedup Sweep
	// Judge is the records the judged dataset leaves out, against grounded; nil without a judged dataset.
	Judge *Confusion
}

// A label is one short hand-written line: anything this long is not one.
const maxLabelBytes = 64 << 10

// A judge's reject holds the input's line once more, escaped again, and the judge's replies, one for each document of an unanswerable record, each at most six bytes in the line for every byte of its response.
const maxRejectLineBytes = 6*maxLineBytes + recipe.MaxUnanswerableDocuments*6*maxResponseBytes + 1<<20

// maxResponseBytes is the model call's limit on a whole response.
const maxResponseBytes = 8 << 20

// maxReplyBytes bounds a reply's content as decoded from one response: an invalid byte becomes U+FFFD, three bytes, so it can be longer than the response, never more than three times.
const maxReplyBytes = 3 * maxResponseBytes

// scored is what calibration needs of one record of data.jsonl.
type scored struct {
	answerable bool
	rerank     *float64
	similarity *float64
	sum        [sha256.Size]byte
}

// Calibrate measures the grounding and dedup cut-offs, and the judge when a judged dataset is given, against hand labels. It writes nothing and calls no model.
func Calibrate(opt CalibrateOptions) (Calibration, error) {
	rec, err := recipe.Load(opt.Recipe)
	if err != nil {
		return Calibration{}, err
	}
	if rec.Kind != "qa" {
		return Calibration{}, errors.New("calibrate takes a qa recipe: its labels are about qa records")
	}
	in, err := dataset.OpenInput(opt.In, rec.Hash)
	if err != nil {
		return Calibration{}, fmt.Errorf("input directory: %w", err)
	}
	defer in.Close()
	// The input must be what this recipe and its corpus generate, checked as the judge pass checks it: the labels are about its records.
	if in.Manifest.Corpus == nil || in.Manifest.Corpus.SHA256 != rec.Documents().SHA256 {
		return Calibration{}, errors.New("input directory: the dataset was generated from another corpus than the recipe's is now")
	}
	if err := sameOrigin(in.Manifest, described(rec)); err != nil {
		return Calibration{}, err
	}
	if _, err := (&pass{rec: rec, in: in}).scan(); err != nil {
		return Calibration{}, err
	}
	records, err := scoredRecords(in)
	if err != nil {
		return Calibration{}, fmt.Errorf("input directory: %w", err)
	}
	labels, err := readLabels(opt.Labels, records)
	if err != nil {
		return Calibration{}, err
	}
	c := Calibration{Labels: len(labels)}
	for _, l := range labels {
		if records[l.Index].answerable {
			c.Answerable++
		}
		if !l.Grounded {
			c.NotGrounded++
		}
		if l.DuplicateOf != nil {
			c.Duplicates++
		}
	}
	c.Grounding = groundingSweep(labels, records)
	c.Dedup = dedupSweep(labels, records)
	if opt.Judged != "" {
		kept, err := keptByJudge(opt.Judged, rec, in, records)
		if err != nil {
			return Calibration{}, err
		}
		var judge Confusion
		for _, l := range labels {
			count(&judge, !kept[l.Index], !l.Grounded)
		}
		c.Judge = &judge
	}
	return c, nil
}

// groundingSweep rejects an answerable record whose rerank_score is below the cut-off.
func groundingSweep(labels []Label, records map[int]scored) Sweep {
	return sweep(labels, records, func(r scored, l Label) (applies bool, value *float64, bad bool) {
		return r.answerable, r.rerank, !l.Grounded
	}, func(value, cutoff float64) bool { return value < cutoff })
}

// dedupSweep rejects a record whose nearest_similarity is at or above the cut-off.
func dedupSweep(labels []Label, records map[int]scored) Sweep {
	return sweep(labels, records, func(r scored, l Label) (applies bool, value *float64, bad bool) {
		return true, r.similarity, l.DuplicateOf != nil
	}, func(value, cutoff float64) bool { return value >= cutoff })
}

// count adds one labelled record to a confusion.
func count(c *Confusion, rejected, bad bool) {
	switch {
	case rejected && bad:
		c.Rejected++
		c.Right++
	case rejected:
		c.Rejected++
		c.Wrong++
	case bad:
		c.Missed++
	}
}

// sweep tries every value the labelled records carry as the cut-off; rejects says whether a record with that value is rejected at that cut-off. A record without the value is kept at every cut-off.
func sweep(labels []Label, records map[int]scored, of func(scored, Label) (applies bool, value *float64, bad bool), rejects func(value, cutoff float64) bool) Sweep {
	type point struct {
		value *float64
		bad   bool
	}
	var s Sweep
	var points []point
	var cutoffs []float64
	for _, l := range labels {
		applies, value, bad := of(records[l.Index], l)
		if !applies {
			continue
		}
		s.Records++
		if bad {
			s.Bad++
		}
		if value == nil {
			s.Unscored++
		} else {
			cutoffs = append(cutoffs, *value)
		}
		points = append(points, point{value, bad})
	}
	slices.Sort(cutoffs)
	for _, cutoff := range slices.Compact(cutoffs) {
		cut := Cut{Cutoff: cutoff}
		for _, p := range points {
			count(&cut.Confusion, p.value != nil && rejects(*p.value, cutoff), p.bad)
		}
		s.Cuts = append(s.Cuts, cut)
	}
	return s
}

// scoredRecords reads what calibration needs of each line of data.jsonl, by record index; the judge pass's scan has checked every line first.
func scoredRecords(in *dataset.Input) (map[int]scored, error) {
	records := map[int]scored{}
	err := eachLine(in, dataset.DataFile, maxLineBytes, func(n int, line []byte) error {
		var found struct {
			Index      *int     `json:"index"`
			Answerable *bool    `json:"answerable"`
			Rerank     *float64 `json:"rerank_score"`
			Similarity *float64 `json:"nearest_similarity"`
		}
		if err := json.Unmarshal(line, &found); err != nil || found.Index == nil || found.Answerable == nil {
			return fmt.Errorf("%s line %d %w", dataset.DataFile, n, errNotThisRecipes)
		}
		if _, twice := records[*found.Index]; twice {
			return fmt.Errorf("%s line %d %w", dataset.DataFile, n, errNotThisRecipes)
		}
		records[*found.Index] = scored{answerable: *found.Answerable, rerank: found.Rerank, similarity: found.Similarity, sum: sha256.Sum256(line)}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return records, nil
}

// keptByJudge is the records the judged dataset of the input keeps, by index. The directory must be what the judge writes: its data.jsonl the input's lines it keeps, in order; its rejects.jsonl the input's rejects as they are, then its own reject of every other record, in record order, with the replies and the reason it gives for them; its manifest the input's with the judge's counts and filter line. A record left out with no reject is not one the judge turned down.
func keptByJudge(dir string, rec *recipe.Recipe, in *dataset.Input, records map[int]scored) (map[int]bool, error) {
	judged, err := dataset.OpenJudged(dir, rec.Hash, in.ManifestSHA256, instructionsSHA256)
	if err != nil {
		return nil, fmt.Errorf("judged directory: %w", err)
	}
	defer judged.Close()
	var carried [][sha256.Size]byte
	err = eachLine(in, dataset.RejectsFile, maxLineBytes, func(_ int, line []byte) error {
		carried = append(carried, sha256.Sum256(line))
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("input directory: %w", err)
	}
	if judged.Manifest.Counts.Records != in.Manifest.Counts.Records {
		return nil, fmt.Errorf("judged directory: its manifest counts %d records, the input's %d", judged.Manifest.Counts.Records, in.Manifest.Counts.Records)
	}
	kept := map[int]bool{}
	lastKept := -1
	err = eachLine(judged, dataset.DataFile, maxLineBytes, func(n int, line []byte) error {
		var found struct {
			Index *int `json:"index"`
		}
		if err := json.Unmarshal(line, &found); err != nil || found.Index == nil {
			return fmt.Errorf("%s line %d is not a qa record", dataset.DataFile, n)
		}
		// The judge keeps the input's lines in the input's order, which is record order.
		record, ok := records[*found.Index]
		if !ok || record.sum != sha256.Sum256(line) || *found.Index <= lastKept {
			return fmt.Errorf("%s line %d is not a line of the input's %s in its order", dataset.DataFile, n, dataset.DataFile)
		}
		lastKept = *found.Index
		kept[*found.Index] = true
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("judged directory: %w", err)
	}
	if accepted := judged.Manifest.Counts.Accepted; len(kept) != accepted {
		return nil, fmt.Errorf("judged directory: %s has %d records, its manifest counts %d accepted", dataset.DataFile, len(kept), accepted)
	}
	turnedDown := map[int]bool{}
	rejected, last := 0, -1
	err = eachLine(judged, dataset.RejectsFile, maxRejectLineBytes, func(n int, line []byte) error {
		rejected = n
		if n <= len(carried) {
			if sha256.Sum256(line) != carried[n-1] {
				return fmt.Errorf("%s line %d is not line %d of the input's %s: the judge carries those first, as they are", dataset.RejectsFile, n, n, dataset.RejectsFile)
			}
			return nil
		}
		r, ok := dataset.ParseReject(line)
		if !ok {
			return fmt.Errorf("%s line %d is not a reject as the tool writes it", dataset.RejectsFile, n)
		}
		// The reject holds the input's line of its record, byte for byte: an index alone could name any record.
		record, ok := records[r.Index]
		// And what the judge replied, one reply for each document it was asked about, with the reason the judge gives for those replies.
		if r.Filter != "judge" || !ok || r.Index <= last || kept[r.Index] || record.sum != sha256.Sum256([]byte(r.Raw)) || !judgeGave(rec.Sample(r.Index), r) {
			return fmt.Errorf("%s line %d is not the judge's one reject of a record of the input that it does not keep", dataset.RejectsFile, n)
		}
		last = r.Index
		turnedDown[r.Index] = true
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("judged directory: %w", err)
	}
	if rejected < len(carried) {
		return nil, fmt.Errorf("judged directory: %s has %d lines, fewer than the input's %d rejects the judge carries", dataset.RejectsFile, rejected, len(carried))
	}
	for _, index := range slices.Sorted(maps.Keys(records)) {
		if !kept[index] && !turnedDown[index] {
			return nil, fmt.Errorf("judged directory: record %d of the input is neither kept nor rejected by the judge", index)
		}
	}
	// The judge the manifest names, as this recipe allows it: only its endpoint and model can be set from outside, the rest is the recipe's.
	named := judged.Manifest.Judge
	judge, err := rec.JudgeWith(recipe.JudgeOverride{Endpoint: named.Endpoint, ModelID: named.Model.ID, FileSHA256: named.Model.FileSHA256, Family: named.Model.Family})
	if err != nil {
		return nil, fmt.Errorf("judged directory: its manifest names a judge this recipe does not allow: %w", err)
	}
	// The manifest the judge writes, byte for byte: the input's, with that judge, the counts of these files and the judge's line after the input's filters. Only the hashes are its own.
	want := in.Manifest
	want.Judge, want.Files = judgeInfo(judge, in.ManifestSHA256), judged.Manifest.Files
	want.Counts = dataset.Counts{Records: in.Manifest.Counts.Records, Accepted: len(kept), Rejected: in.Manifest.Counts.Rejected + len(turnedDown)}
	want.Filters = append(slices.Clone(in.Manifest.Filters), dataset.NewFilterStat("judge", len(records), len(turnedDown)))
	if text, err := want.Text(); err != nil || !bytes.Equal(text, judged.ManifestText) {
		return nil, errors.New("judged directory: its manifest is not the one the judge writes for this input and these files")
	}
	return kept, nil
}

// judgeGave reports whether the judge gives r's reason for r's replies about the record of this sample, one reply for each document it was asked about. A reply's finish reason is not kept with the reject, so each reply may have been cut off or not.
func judgeGave(sample recipe.Sample, r dataset.Reject) bool {
	asked := len(sample.Documents)
	if sample.Answerable {
		asked = 1
	}
	if r.Reason == "" || len(r.JudgeReplies) != asked {
		return false
	}
	// Each reply is the content of one response, which the model call takes up to maxResponseBytes.
	for _, reply := range r.JudgeReplies {
		if len(reply) > maxReplyBytes {
			return false
		}
	}
	// Documents of the same text make the same request, answered once from the cache: their replies are one reply, cut off or not together.
	same := make([]int, asked)
	for n := range asked {
		same[n] = n
		for m := range n {
			if sample.Documents[m].Text == sample.Documents[n].Text {
				same[n] = m
				break
			}
		}
		if r.JudgeReplies[n] != r.JudgeReplies[same[n]] {
			return false
		}
	}
	record := asRecord(r.Index, sample, []byte(r.Raw))
	record.Judged = make([]filter.JudgeReply, asked)
	// At most recipe.MaxUnanswerableDocuments replies: 16 ways to have cut some off.
	for cut := 0; cut < 1<<asked; cut++ {
		for n, content := range r.JudgeReplies {
			finish := "stop"
			if cut&(1<<same[n]) != 0 {
				finish = "length"
			}
			record.Judged[n] = filter.JudgeReply{DocumentID: sample.Documents[n].ID, Content: content, FinishReason: finish}
		}
		if reason, err := (filter.Judge{}).Check(context.Background(), record); err == nil && reason == r.Reason {
			return true
		}
	}
	return false
}

// eachLine reads one of the two JSONL files of a dataset, checked against its manifest, a line of at most limit bytes at a time.
func eachLine(in *dataset.Input, name string, limit int, do func(n int, line []byte) error) error {
	r, matches := in.Checked(name)
	reader := bufio.NewReaderSize(r, 64<<10)
	for n := 1; ; n++ {
		line, err := readLineUpTo(reader, limit)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return fmt.Errorf("%s line %d %w", name, n, err)
		}
		if err := do(n, line); err != nil {
			return err
		}
	}
	return matches()
}

// readLabels reads the labels file: one object per line with exactly index, grounded and duplicate_of, each of a record of data.jsonl. It stops at the first wrong line, says which, and never repeats what the line holds.
func readLabels(path string, records map[int]scored) ([]Label, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("labels: %w", err)
	}
	defer file.Close()
	reader := bufio.NewReaderSize(file, 64<<10)
	var labels []Label
	labelled := map[int]int{}
	for n := 1; ; n++ {
		line, err := nextLabelLine(reader, n == 1)
		if errors.Is(err, io.EOF) {
			break
		}
		if errors.Is(err, errLabelTooLong) {
			return nil, fmt.Errorf("labels line %d: %w", n, err)
		}
		if err != nil {
			return nil, fmt.Errorf("labels: %w", err)
		}
		label, err := parseLabel(line)
		if err == nil {
			err = checkLabel(label, n, records, labelled)
		}
		if err != nil {
			return nil, fmt.Errorf("labels line %d: %w", n, err)
		}
		labels = append(labels, label)
	}
	if len(labels) == 0 {
		return nil, errors.New("labels: the file has no labels")
	}
	return labels, nil
}

var errLabelTooLong = fmt.Errorf("is longer than %d bytes", maxLabelBytes)

// An editor on Windows may start the file with a byte order mark and end lines with CRLF.
var byteOrderMark = []byte("\xef\xbb\xbf")

// nextLabelLine returns the next line without its newline, its carriage return or a byte order mark, the last line too when no newline ends it, and io.EOF after it.
// It reads the file only while the line so far is within the limit, one read at a time: a line over it is refused without waiting on what follows.
func nextLabelLine(r *bufio.Reader, first bool) ([]byte, error) {
	var line []byte
	for {
		// Reads once when nothing is buffered, not at all otherwise.
		if _, err := r.Peek(1); err != nil {
			switch {
			case !errors.Is(err, io.EOF):
				return nil, err
			case len(line) == 0:
				return nil, io.EOF
			}
			return trimLabel(line, first), nil
		}
		buffered, _ := r.Peek(r.Buffered())
		end := bytes.IndexByte(buffered, '\n')
		part := buffered
		if end >= 0 {
			part = buffered[:end+1]
		}
		line = append(line, part...)
		if _, err := r.Discard(len(part)); err != nil {
			return nil, err
		}
		// Over the limit without what may be trimmed, the line is too long whatever follows.
		label := trimLabel(line, first)
		if len(label) > maxLabelBytes {
			return nil, errLabelTooLong
		}
		if end >= 0 {
			return label, nil
		}
	}
}

// trimLabel is the line without its newline, its carriage return, and on the first line a byte order mark.
func trimLabel(line []byte, first bool) []byte {
	label := bytes.TrimSuffix(bytes.TrimSuffix(line, []byte("\n")), []byte("\r"))
	if first {
		label = bytes.TrimPrefix(label, byteOrderMark)
	}
	return label
}

// parseLabel reads one line strictly: a member twice, a member of another name, or one missing is refused, and so is anything after the object.
func parseLabel(line []byte) (Label, error) {
	const want = "is not one object with the members index, grounded and duplicate_of"
	dec := json.NewDecoder(bytes.NewReader(line))
	if open, err := dec.Token(); err != nil || open != json.Delim('{') {
		return Label{}, errors.New(want)
	}
	var label Label
	seen := map[string]bool{}
	for dec.More() {
		token, err := dec.Token()
		name, isName := token.(string)
		if err != nil || !isName || seen[name] {
			return Label{}, errors.New(want)
		}
		seen[name] = true
		var raw json.RawMessage
		if err := dec.Decode(&raw); err != nil {
			return Label{}, errors.New(want)
		}
		switch name {
		case "index":
			err = json.Unmarshal(raw, &label.Index)
			if err == nil && (string(raw) == "null" || label.Index < 0) {
				err = errors.New("not an index")
			}
		case "grounded":
			var grounded *bool
			err = json.Unmarshal(raw, &grounded)
			if err == nil && grounded == nil {
				err = errors.New("not a boolean")
			}
			if grounded != nil {
				label.Grounded = *grounded
			}
		case "duplicate_of":
			err = json.Unmarshal(raw, &label.DuplicateOf)
			if err == nil && label.DuplicateOf != nil && *label.DuplicateOf < 0 {
				err = errors.New("not an index")
			}
		default:
			err = errors.New("another member")
		}
		if err != nil {
			return Label{}, errors.New(want)
		}
	}
	if closing, err := dec.Token(); err != nil || closing != json.Delim('}') {
		return Label{}, errors.New(want)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) || len(seen) != 3 {
		return Label{}, errors.New(want)
	}
	return label, nil
}

// checkLabel refuses a label of a record that is not in data.jsonl, of a record labelled on an earlier line, and a duplicate_of that is not an earlier record of data.jsonl. labelled holds the line of each record labelled so far.
func checkLabel(l Label, n int, records map[int]scored, labelled map[int]int) error {
	if _, ok := records[l.Index]; !ok {
		return fmt.Errorf("record %d is not in %s", l.Index, dataset.DataFile)
	}
	if first, twice := labelled[l.Index]; twice {
		return fmt.Errorf("record %d is labelled on line %d already", l.Index, first)
	}
	labelled[l.Index] = n
	if d := l.DuplicateOf; d != nil {
		if _, ok := records[*d]; !ok || *d >= l.Index {
			return fmt.Errorf("duplicate_of %d is not an earlier record of %s", *d, dataset.DataFile)
		}
	}
	return nil
}
