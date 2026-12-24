package runner

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/corpus"
	"github.com/cristiangirlea/datagen/internal/dataset"
	"github.com/cristiangirlea/datagen/internal/filter"
	"github.com/cristiangirlea/datagen/internal/recipe"
)

func TestSweepCountsEachCutOff(t *testing.T) {
	records := map[int]scored{
		0: {answerable: true, rerank: new(0.1)},
		1: {answerable: true, rerank: new(0.5), similarity: new(0.2)},
		2: {answerable: false, similarity: new(0.9)},
		3: {answerable: true, rerank: new(0.5), similarity: new(0.95)},
		4: {answerable: true},
	}
	labels := []Label{
		{Index: 0, Grounded: false},
		{Index: 1, Grounded: true},
		{Index: 2, Grounded: true},
		{Index: 3, Grounded: true, DuplicateOf: new(1)},
		{Index: 4, Grounded: false},
	}
	// Record 4 has no score: it is kept at every cut-off, and missed at every one, since it is bad.
	want := Sweep{Records: 4, Bad: 2, Unscored: 1, Cuts: []Cut{
		{0.1, Confusion{Rejected: 0, Right: 0, Wrong: 0, Missed: 2}},
		{0.5, Confusion{Rejected: 1, Right: 1, Wrong: 0, Missed: 1}},
	}}
	if got := groundingSweep(labels, records); !reflect.DeepEqual(got, want) {
		t.Errorf("grounding %+v, want %+v", got, want)
	}
	want = Sweep{Records: 5, Bad: 1, Unscored: 2, Cuts: []Cut{
		{0.2, Confusion{Rejected: 3, Right: 1, Wrong: 2, Missed: 0}},
		{0.9, Confusion{Rejected: 2, Right: 1, Wrong: 1, Missed: 0}},
		{0.95, Confusion{Rejected: 1, Right: 1, Wrong: 0, Missed: 0}},
	}}
	if got := dedupSweep(labels, records); !reflect.DeepEqual(got, want) {
		t.Errorf("dedup %+v, want %+v", got, want)
	}
}

func TestSweepTiesAtTheCutOff(t *testing.T) {
	// Two records share a value, one bad and one not; a third is higher.
	records := map[int]scored{
		0: {answerable: true, rerank: new(0.5), similarity: new(0.5)},
		1: {answerable: true, rerank: new(0.5), similarity: new(0.5)},
		2: {answerable: true, rerank: new(0.7), similarity: new(0.7)},
	}
	labels := []Label{{Index: 0, Grounded: false}, {Index: 1, Grounded: true, DuplicateOf: new(0)}, {Index: 2, Grounded: true}}
	// Grounding rejects below the cut-off: at 0.5 neither tied record, at 0.7 both.
	want := Sweep{Records: 3, Bad: 1, Cuts: []Cut{
		{0.5, Confusion{Missed: 1}},
		{0.7, Confusion{Rejected: 2, Right: 1, Wrong: 1}},
	}}
	if got := groundingSweep(labels, records); !reflect.DeepEqual(got, want) {
		t.Errorf("grounding %+v, want %+v", got, want)
	}
	// Dedup rejects at or above it: at 0.5 all three, at 0.7 the higher one only.
	want = Sweep{Records: 3, Bad: 1, Cuts: []Cut{
		{0.5, Confusion{Rejected: 3, Right: 1, Wrong: 2}},
		{0.7, Confusion{Rejected: 1, Wrong: 1, Missed: 1}},
	}}
	if got := dedupSweep(labels, records); !reflect.DeepEqual(got, want) {
		t.Errorf("dedup %+v, want %+v", got, want)
	}
}

func TestPrecisionAndRecallHaveNoValueWithoutRecordsToShare(t *testing.T) {
	if p, r := (Confusion{Missed: 2}).Precision(), (Confusion{Missed: 2}).Recall(); p != nil || r == nil || *r != 0 {
		t.Errorf("nothing rejected: precision %v, recall %v", p, r)
	}
	if p, r := (Confusion{Rejected: 4, Wrong: 4}).Precision(), (Confusion{Rejected: 4, Wrong: 4}).Recall(); p == nil || *p != 0 || r != nil {
		t.Errorf("nothing bad: precision %v, recall %v", p, r)
	}
	c := Confusion{Rejected: 4, Right: 3, Wrong: 1, Missed: 1}
	if *c.Precision() != 0.75 || *c.Recall() != 0.75 {
		t.Errorf("precision %v, recall %v", *c.Precision(), *c.Recall())
	}
}

func TestParseLabel(t *testing.T) {
	good := map[string]Label{
		`{"index":3,"grounded":true,"duplicate_of":null}`:                        {Index: 3, Grounded: true},
		`{"duplicate_of":1,"grounded":false,"index":7}`:                          {Index: 7, DuplicateOf: new(1)},
		" { \"index\" : 0 , \"grounded\" : false , \"duplicate_of\" : null } \r": {Index: 0},
	}
	for line, want := range good {
		got, err := parseLabel([]byte(line))
		if err != nil || !reflect.DeepEqual(got, want) {
			t.Errorf("%s: %+v, %v", line, got, err)
		}
	}
	for _, line := range []string{
		``,
		`[]`,
		`{"index":3,"grounded":true}`,
		`{"index":3,"duplicate_of":null}`,
		`{"grounded":true,"duplicate_of":null}`,
		`{"index":3,"grounded":true,"duplicate_of":null,"note":"x"}`,
		`{"index":3,"index":4,"grounded":true,"duplicate_of":null}`,
		`{"index":3,"grounded":true,"duplicate_of":null}{}`,
		`{"index":3,"grounded":true,"duplicate_of":null} x`,
		`{"index":3.5,"grounded":true,"duplicate_of":null}`,
		`{"index":1e1,"grounded":true,"duplicate_of":null}`,
		`{"index":-1,"grounded":true,"duplicate_of":null}`,
		`{"index":null,"grounded":true,"duplicate_of":null}`,
		`{"index":"3","grounded":true,"duplicate_of":null}`,
		`{"index":3,"grounded":null,"duplicate_of":null}`,
		`{"index":3,"grounded":"true","duplicate_of":null}`,
		`{"index":3,"grounded":true,"duplicate_of":-2}`,
		`{"index":3,"grounded":true,"duplicate_of":"1"}`,
		`{"index":3,"grounded":true,"duplicate_of":null`,
	} {
		if got, err := parseLabel([]byte(line)); err == nil {
			t.Errorf("%q was read as %+v", line, got)
		} else if err.Error() != "is not one object with the members index, grounded and duplicate_of" {
			t.Errorf("%q: %v", line, err)
		}
	}
}

func writeLabels(t *testing.T, text string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "labels.jsonl")
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestReadLabels(t *testing.T) {
	records := map[int]scored{1: {}, 2: {}}
	path := writeLabels(t, "\xef\xbb\xbf"+`{"index":1,"grounded":true,"duplicate_of":null}`+"\r\n"+`{"index":2,"grounded":false,"duplicate_of":1}`)
	labels, err := readLabels(path, records)
	if err != nil {
		t.Fatal(err)
	}
	if want := []Label{{Index: 1, Grounded: true}, {Index: 2, DuplicateOf: new(1)}}; !reflect.DeepEqual(labels, want) {
		t.Errorf("labels %+v", labels)
	}
	secret := "SKUA-SECRET-5120"
	for text, want := range map[string]string{
		"":   "labels: the file has no labels",
		"\n": "labels line 1: is not one object with the members index, grounded and duplicate_of",
		`{"index":1,"grounded":true,"duplicate_of":null}` + "\n\n":                                         "labels line 2: is not one object with the members index, grounded and duplicate_of",
		`{"index":1,"grounded":true,"duplicate_of":null,"` + secret + `":1}`:                               "labels line 1: is not one object with the members index, grounded and duplicate_of",
		`{"index":1,"grounded":true,"duplicate_of":null,"x":"` + strings.Repeat("a", maxLabelBytes) + `"}`: fmt.Sprintf("labels line 1: is longer than %d bytes", maxLabelBytes),
	} {
		_, err := readLabels(writeLabels(t, text), records)
		if err == nil || err.Error() != want {
			t.Errorf("%.60q: %v, want %q", text, err, want)
		}
	}
	// A line of exactly the limit, padded with spaces, is read whatever ends it; one byte more is refused with its line number.
	label := `{"index":1,"grounded":true,"duplicate_of":null}`
	full := `{"index":2,"grounded":true,"duplicate_of":null}` + strings.Repeat(" ", maxLabelBytes-len(label))
	if labels, err := readLabels(writeLabels(t, label+"\r\n"+full+"\r\n"), records); err != nil || len(labels) != 2 {
		t.Errorf("a line of the limit with CRLF: %v, %v", labels, err)
	}
	if _, err := readLabels(writeLabels(t, label+"\n"+full+" \n"), records); err == nil || err.Error() != fmt.Sprintf("labels line 2: is longer than %d bytes", maxLabelBytes) {
		t.Errorf("a line over the limit: %v", err)
	}
	for _, padding := range []int{maxLabelBytes, 16 << 20} {
		_, err := readLabels(writeLabels(t, `{"index":2,"grounded":true,"duplicate_of":null}`+"\n"+label+strings.Repeat(" ", padding)+"\n"+label+"\n"), records)
		if err == nil || err.Error() != fmt.Sprintf("labels line 2: is longer than %d bytes", maxLabelBytes) {
			t.Errorf("a second line %d bytes over a label: %v", padding, err)
		}
	}
	if _, err := readLabels(filepath.Join(t.TempDir(), "missing.jsonl"), records); err == nil || !strings.HasPrefix(err.Error(), "labels: ") {
		t.Errorf("a missing file: %v", err)
	}
}

func TestLabelsAreCheckedAgainstTheDataAsTheyAreRead(t *testing.T) {
	records := map[int]scored{0: {}, 2: {}, 5: {}}
	line := func(index int, duplicate string) string {
		return fmt.Sprintf(`{"index":%d,"grounded":true,"duplicate_of":%s}`, index, duplicate) + "\n"
	}
	if labels, err := readLabels(writeLabels(t, line(0, "null")+line(5, "2")+line(2, "0")), records); err != nil || len(labels) != 3 {
		t.Fatalf("%v, %v", labels, err)
	}
	// Each case ends with a line that is not a label: the wrong label before it stops the reading first.
	for _, tc := range []struct {
		text, want string
	}{
		{line(1, "null"), "labels line 1: record 1 is not in data.jsonl"},
		{line(0, "null") + line(2, "null") + line(0, "null"), "labels line 3: record 0 is labelled on line 1 already"},
		{line(2, "5"), "labels line 1: duplicate_of 5 is not an earlier record of data.jsonl"},
		{line(2, "2"), "labels line 1: duplicate_of 2 is not an earlier record of data.jsonl"},
		{line(5, "1"), "labels line 1: duplicate_of 1 is not an earlier record of data.jsonl"},
	} {
		if _, err := readLabels(writeLabels(t, tc.text+"not a label\n"), records); err == nil || err.Error() != tc.want {
			t.Errorf("%q: %v, want %q", tc.text, err, tc.want)
		}
	}
}

// failingAfter gives its bytes and then an error, and says whether it was read past them: a file still being written would have made that read wait.
type failingAfter struct {
	data     []byte
	readPast bool
}

func (f *failingAfter) Read(p []byte) (int, error) {
	if len(f.data) == 0 {
		f.readPast = true
		return 0, errors.New("read past the limit")
	}
	n := copy(p, f.data)
	f.data = f.data[n:]
	return n, nil
}

func TestALabelLineOverTheLimitIsRefusedWhateverFollows(t *testing.T) {
	limit, bom := strings.Repeat(" ", maxLabelBytes), string(byteOrderMark)
	for _, tc := range []struct {
		data  string
		first bool
		want  error
	}{
		// One byte over the limit: the line is too long, and nothing after it is read.
		{limit + " ", false, errLabelTooLong},
		{bom + limit + " ", true, errLabelTooLong},
		{limit + "\r ", false, errLabelTooLong},
		// A byte order mark only starts the file.
		{bom + limit, false, errLabelTooLong},
		{limit + strings.Repeat(" ", 4097), false, errLabelTooLong},
		// The limit and what ends the line: read, and nothing after it.
		{limit + "\r\n", false, nil},
		{bom + limit + "\r\n", true, nil},
		{limit + "\n", true, nil},
	} {
		source := &failingAfter{data: []byte(tc.data)}
		line, err := nextLabelLine(bufio.NewReaderSize(source, 4096), tc.first)
		if !errors.Is(err, tc.want) || err == nil && string(line) != limit || source.readPast {
			t.Errorf("%d bytes, first %v: %d bytes, %v, read past them %v; want %v", len(tc.data), tc.first, len(line), err, source.readPast, tc.want)
		}
	}
}

// calibrationLine is what the test reads of a line of data.jsonl.
type calibrationLine struct {
	Index      int      `json:"index"`
	Answerable bool     `json:"answerable"`
	Rerank     *float64 `json:"rerank_score"`
	Similarity *float64 `json:"nearest_similarity"`
}

// judgedSpace is a bridge run of fixedScenario and a judge pass that turns down the first answerable record and the last unanswerable one.
func judgedSpace(t *testing.T) (s *bridgeSpace, lines []calibrationLine, rejectedAnswerable, rejectedUnanswerable int) {
	t.Helper()
	s = newBridgeSpace(t)
	fixedScenario(s.qaSpace)
	s.mustRunBridge(4)
	lines = calibrationLines(t, s.dataset()[0])
	rejectedAnswerable, rejectedUnanswerable = -1, -1
	for _, l := range lines {
		if l.Answerable && rejectedAnswerable < 0 {
			rejectedAnswerable = l.Index
		}
		if !l.Answerable {
			rejectedUnanswerable = l.Index
		}
	}
	s.sc.setJudge(func(index int, document string, a asked) (string, string) {
		switch index {
		case rejectedAnswerable:
			return `{"reason":"r","supported":false}`, "stop"
		case rejectedUnanswerable:
			return `{"reason":"r","answers":true}`, "stop"
		}
		return "", ""
	})
	s.mustJudge()
	return s, lines, rejectedAnswerable, rejectedUnanswerable
}

func TestCalibrateAGeneratedAndAJudgedDataset(t *testing.T) {
	s, lines, rejectedAnswerable, rejectedUnanswerable := judgedSpace(t)
	// Every record is labelled: the rejected answerable record and the lowest-scored other answerable one are not grounded, and the last record repeats the first.
	lowest := -1
	for _, l := range lines {
		if l.Answerable && l.Index != rejectedAnswerable && (lowest < 0 || *l.Rerank < *lines[indexOf(lines, lowest)].Rerank) {
			lowest = l.Index
		}
	}
	first, last := lines[0].Index, lines[len(lines)-1].Index
	var text strings.Builder
	for _, l := range lines {
		duplicate := "null"
		if l.Index == last {
			duplicate = fmt.Sprint(first)
		}
		fmt.Fprintf(&text, `{"index":%d,"grounded":%t,"duplicate_of":%s}`+"\n", l.Index, l.Index != rejectedAnswerable && l.Index != lowest, duplicate)
	}
	c, err := Calibrate(CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: writeLabels(t, text.String()), Judged: s.judged})
	if err != nil {
		t.Fatal(err)
	}
	var answerable int
	rerank, similarity := map[float64]bool{}, map[float64]bool{}
	for _, l := range lines {
		if l.Answerable {
			answerable++
			rerank[*l.Rerank] = true
		}
		if l.Similarity != nil {
			similarity[*l.Similarity] = true
		}
	}
	if c.Labels != len(lines) || c.Answerable != answerable || c.NotGrounded != 2 || c.Duplicates != 1 {
		t.Errorf("counts %+v", c)
	}
	if g := c.Grounding; g.Records != answerable || g.Bad != 2 || g.Unscored != 0 || len(g.Cuts) != len(rerank) {
		t.Errorf("grounding %+v", g)
	}
	// The first record has no earlier one to be like.
	if d := c.Dedup; d.Records != len(lines) || d.Bad != 1 || d.Unscored != 1 || len(d.Cuts) != len(similarity) {
		t.Errorf("dedup %+v", d)
	}
	// At the highest cut-off dedup rejects only the records with the highest similarity.
	if top := c.Dedup.Cuts[len(c.Dedup.Cuts)-1]; top.Rejected < 1 || top.Rejected+top.Missed < 1 {
		t.Errorf("dedup at the top %+v", top)
	}
	if c.Judge == nil || *c.Judge != (Confusion{Rejected: 2, Right: 1, Wrong: 1, Missed: 1}) {
		t.Errorf("judge %+v (rejected %d and %d)", c.Judge, rejectedAnswerable, rejectedUnanswerable)
	}
	without, err := Calibrate(CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: writeLabels(t, text.String())})
	if err != nil || without.Judge != nil || !reflect.DeepEqual(without.Grounding, c.Grounding) {
		t.Errorf("without the judged dataset: %+v, %v", without, err)
	}
}

func indexOf(lines []calibrationLine, index int) int {
	for i, l := range lines {
		if l.Index == index {
			return i
		}
	}
	return -1
}

func TestCalibrateRefusesDirectoriesThatAreNotTheirs(t *testing.T) {
	s, lines, _, _ := judgedSpace(t)
	labels := writeLabels(t, fmt.Sprintf(`{"index":%d,"grounded":true,"duplicate_of":null}`+"\n", lines[0].Index))
	for _, tc := range []struct {
		name    string
		options CalibrateOptions
		want    string
	}{
		{"the judged dataset as the input", CalibrateOptions{Recipe: s.recipe, In: s.judged, Labels: labels},
			"input directory: the dataset is a judged one: judge the generated dataset"},
		{"the input as the judged dataset", CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: labels, Judged: s.out},
			"judged directory: the dataset is a generated one, not a judged one"},
		{"a label of no record", CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: writeLabels(t, `{"index":999,"grounded":true,"duplicate_of":null}`)},
			"labels line 1: record 999 is not in data.jsonl"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := Calibrate(tc.options); err == nil || err.Error() != tc.want {
				t.Errorf("err = %v, want %q", err, tc.want)
			}
		})
	}
	t.Run("a changed data.jsonl", func(t *testing.T) {
		data := filepath.Join(s.judged, "data.jsonl")
		text, err := os.ReadFile(data)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(data); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(data, append(text, text[:strings.Index(string(text), "\n")+1]...), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err = Calibrate(CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: labels, Judged: s.judged})
		if want := "judged directory: data.jsonl does not match its manifest: the dataset is incomplete or was changed after it was written"; err == nil || err.Error() != want {
			t.Errorf("err = %v", err)
		}
	})
	// Datasets whose files match their manifests but whose lines are not what a run or a judge pass writes.
	input, judged := files(t, s.out), files(t, s.judged)
	inputLines := strings.SplitAfter(strings.TrimSuffix(input[0], "\n"), "\n")
	firstJudgeReject := 0
	for i, line := range strings.Split(judged[1], "\n") {
		if strings.Contains(line, `"filter":"judge"`) {
			firstJudgeReject = i + 1
			break
		}
	}
	judgedManifest, inputManifest := manifestOf(t, judged[2]), manifestOf(t, input[2])
	inputRejects := strings.Count(input[1], "\n")
	last := lines[len(lines)-1].Index
	for _, tc := range []struct {
		name    string
		judged  bool
		keep    []string
		rejects string
		want    string
		// wrongCount makes the manifest count one accepted record more than the data holds.
		wrongCount bool
	}{
		{"a judged line that is not the input's", true, []string{strings.Replace(inputLines[0], "QUESTION-TEXT", "QUESTION-TEXT-CHANGED", 1)}, "",
			"judged directory: data.jsonl line 1 is not a line of the input's data.jsonl in its order", false},
		{"an input line kept twice", true, []string{inputLines[0], inputLines[0]}, "",
			"judged directory: data.jsonl line 2 is not a line of the input's data.jsonl in its order", false},
		{"a record left out with no reject of the judge", true, inputLines[:len(inputLines)-1], input[1],
			fmt.Sprintf("judged directory: record %d of the input is neither kept nor rejected by the judge", lines[len(lines)-1].Index), false},
		{"a judge reject of a record that is kept", true, inputLines, judged[1],
			fmt.Sprintf("judged directory: rejects.jsonl line %d is not the judge's one reject of a record of the input that it does not keep", firstJudgeReject), false},
		{"a judge reject whose raw line is not its record's", true, inputLines[:len(inputLines)-1], input[1] + fmt.Sprintf(`{"index":%d,"filter":"judge","reason":"r","raw":""}`, last) + "\n",
			fmt.Sprintf("judged directory: rejects.jsonl line %d is not the judge's one reject of a record of the input that it does not keep", inputRejects+1), false},
		{"a judge reject without the judge's replies", true, inputLines[:len(inputLines)-1], input[1] + rejectLine(t, dataset.Reject{Index: last, Filter: "judge", Reason: "r", Raw: strings.TrimSuffix(inputLines[len(inputLines)-1], "\n")}),
			fmt.Sprintf("judged directory: rejects.jsonl line %d is not the judge's one reject of a record of the input that it does not keep", inputRejects+1), false},
		{"a judge reject with its record's line, the judge's replies and its reason", true, inputLines[:len(inputLines)-1], input[1] + rejectLine(t, judgeReject(t, s.recipe, last, strings.TrimSuffix(inputLines[len(inputLines)-1], "\n"))),
			"", false},
		{"a judged data.jsonl with fewer records than its manifest counts", true, inputLines, input[1],
			fmt.Sprintf("judged directory: data.jsonl has %d records, its manifest counts %d accepted", len(inputLines), len(inputLines)+1), true},
		{"an input data.jsonl with fewer records than its manifest counts", false, inputLines[:len(inputLines)-1], input[1],
			fmt.Sprintf("input directory: data.jsonl has %d records, its manifest counts %d accepted", len(inputLines)-1, len(inputLines)), true},
		{"an input line of an index the recipe does not sample", false, []string{strings.Replace(inputLines[0], fmt.Sprintf(`{"index":%d,`, lines[0].Index), `{"index":999,`, 1)}, input[1],
			"input directory: data.jsonl line 1 is not a record this recipe and corpus write", false},
		{"an input line answerable where the recipe samples it unanswerable", false, []string{strings.Replace(inputLines[0], `"answerable":false`, `"answerable":true`, 1)}, input[1],
			"input directory: data.jsonl line 1 is not a record this recipe and corpus write", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := filepath.Join(t.TempDir(), "crafted")
			m, want := inputManifest, dataset.Expect{Recipe: inputManifest.Recipe.SHA256, Corpus: inputManifest.Corpus.SHA256}
			if tc.judged {
				m, want = judgedManifest, dataset.Expect{Recipe: judgedManifest.Recipe.SHA256, Corpus: judgedManifest.Corpus.SHA256, Judged: true, Judge: judgedManifest.Judge}
			}
			// The counts match the data unless the case says otherwise.
			m.Counts.Accepted = len(tc.keep)
			if tc.wrongCount {
				m.Counts.Accepted++
			}
			m.Counts.Rejected = m.Counts.Records - m.Counts.Accepted
			if tc.judged {
				m.Filters = judgeFilters(inputManifest, len(inputLines), m.Counts.Rejected-inputRejects)
			}
			craft(t, dir, want, m, tc.keep, tc.rejects)
			options := CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: labels, Judged: dir}
			if !tc.judged {
				options = CalibrateOptions{Recipe: s.recipe, In: dir, Labels: labels}
			}
			_, err := Calibrate(options)
			if tc.want == "" && err != nil || tc.want != "" && (err == nil || err.Error() != tc.want) {
				t.Errorf("err = %v, want %q", err, tc.want)
			}
		})
	}
	// The judge's rejects.jsonl as it is written: the input's rejects, then the judge's in record order.
	// Each line with its newline: the file ends with one.
	judgedRejects := strings.SplitAfter(judged[1], "\n")
	judgedRejects = judgedRejects[:len(judgedRejects)-1]
	carried, judgeRejects := judgedRejects[:inputRejects], judgedRejects[inputRejects:]
	if strings.Join(carried, "") != input[1] || len(judgeRejects) != 2 {
		t.Fatalf("the judged rejects.jsonl is not the input's rejects and two of the judge:\n%s", judged[1])
	}
	turnedDown := map[int]bool{}
	moreReplies := make([]string, len(judgeRejects))
	var otherVerdict, otherReason, cutOff, longReply, longerReply []string
	for i, line := range judgeRejects {
		r, ok := dataset.ParseReject([]byte(strings.TrimSuffix(line, "\n")))
		if !ok {
			t.Fatalf("not a reject: %s", line)
		}
		turnedDown[r.Index] = true
		more := r
		more.JudgeReplies = append(slices.Clone(r.JudgeReplies), r.JudgeReplies[0])
		moreReplies[i] = rejectLine(t, more)
		// The other verdict in every reply: the reason is no longer the judge's.
		other := r
		other.JudgeReplies = nil
		for _, reply := range r.JudgeReplies {
			other.JudgeReplies = append(other.JudgeReplies, strings.NewReplacer("true", "false", "false", "true").Replace(reply))
		}
		otherVerdict = append(otherVerdict, rejectLine(t, other))
		arbitrary := r
		arbitrary.Reason = "r"
		otherReason = append(otherReason, rejectLine(t, arbitrary))
		// A reply cut off: the judge says so about the first document, whatever the reply holds.
		cut := r
		quoted := r.Reason[strings.Index(r.Reason, `"`) : strings.LastIndex(r.Reason, `"`)+1]
		cut.Reason = "the judge's reply about document " + quoted + ` does not count: finish_reason is not "stop"`
		cutOff = append(cutOff, rejectLine(t, cut))
		// A cut-off reply as long as the content of one response can be, three bytes for each byte of the model call's 8 MiB, and one byte longer.
		limit := 3 * (8 << 20)
		long, longer := cut, cut
		long.JudgeReplies, longer.JudgeReplies = slices.Clone(r.JudgeReplies), slices.Clone(r.JudgeReplies)
		long.JudgeReplies[0], longer.JudgeReplies[0] = strings.Repeat("x", limit), strings.Repeat("x", limit+1)
		longReply, longerReply = append(longReply, rejectLine(t, long)), append(longerReply, rejectLine(t, longer))
	}
	// The judged data.jsonl is the input's lines but the two the judge turned down (the judged directory's own was changed above).
	var judgedKeep []string
	for i, line := range inputLines {
		if !turnedDown[lines[i].Index] {
			judgedKeep = append(judgedKeep, line)
		}
	}
	notTheJudges := func(line int) string {
		return fmt.Sprintf("judged directory: rejects.jsonl line %d is not the judge's one reject of a record of the input that it does not keep", line)
	}
	const notItsManifest = "judged directory: its manifest is not the one the judge writes for this input and these files"
	swapped := slices.Concat(judgedKeep[1:2], judgedKeep[:1], judgedKeep[2:])
	for _, tc := range []struct {
		name    string
		keep    []string
		rejects []string
		adjust  func(*dataset.Manifest)
		want    string
	}{
		{"the judged dataset as the judge wrote it", judgedKeep, judgedRejects, nil, ""},
		{"the judge's rejects with replies it cut off", judgedKeep, slices.Concat(carried, cutOff), nil, ""},
		{"a judge reject with a reply as long as the content of a response can be", judgedKeep, slices.Concat(carried, longReply[:1], judgeRejects[1:]), nil, ""},
		{"a judge reject with a reply longer than the content of a response can be", judgedKeep, slices.Concat(carried, longerReply[:1], judgeRejects[1:]), nil, notTheJudges(inputRejects + 1)},
		{"a judge reject whose replies give the other verdict", judgedKeep, slices.Concat(carried, otherVerdict[:1], judgeRejects[1:]), nil, notTheJudges(inputRejects + 1)},
		{"a judge reject whose replies give the other verdict, of the other kind", judgedKeep, slices.Concat(carried, judgeRejects[:1], otherVerdict[1:]), nil, notTheJudges(inputRejects + 2)},
		{"a judge reject with a reason the judge does not give", judgedKeep, slices.Concat(carried, otherReason[:1], judgeRejects[1:]), nil, notTheJudges(inputRejects + 1)},
		{"a judge reject with a reason the judge does not give, of the other kind", judgedKeep, slices.Concat(carried, judgeRejects[:1], otherReason[1:]), nil, notTheJudges(inputRejects + 2)},
		{"two kept lines out of record order", swapped, judgedRejects, nil,
			"judged directory: data.jsonl line 2 is not a line of the input's data.jsonl in its order"},
		{"a manifest of another seed", judgedKeep, judgedRejects, func(m *dataset.Manifest) { m.Seed++ }, notItsManifest},
		{"a manifest without the input's filter lines", judgedKeep, judgedRejects, func(m *dataset.Manifest) { m.Filters = m.Filters[len(m.Filters)-1:] }, notItsManifest},
		{"a manifest whose judge line counts another number of rejects", judgedKeep, judgedRejects, func(m *dataset.Manifest) {
			m.Filters[len(m.Filters)-1] = dataset.NewFilterStat("judge", len(inputLines), 1)
		}, notItsManifest},
		// Only the judge's endpoint and model can be set from outside the recipe.
		{"a manifest whose judge has other sampling than the recipe's", judgedKeep, judgedRejects, func(m *dataset.Manifest) {
			judge := *m.Judge
			judge.Sampling.MaxTokens++
			m.Judge = &judge
		}, notItsManifest},
		{"a manifest whose judge has another endpoint and model", judgedKeep, judgedRejects, func(m *dataset.Manifest) {
			judge := *m.Judge
			judge.Endpoint, judge.Model.ID, judge.Model.FileSHA256, judge.Model.Family = "http://127.0.0.1:1/v1", "another-judge", strings.Repeat("c", 64), "family-c"
			m.Judge = &judge
		}, ""},
		{"a manifest whose judge is of the generator's family", judgedKeep, judgedRejects, func(m *dataset.Manifest) {
			judge := *m.Judge
			judge.Model.Family = m.Model.Family
			m.Judge = &judge
		}, fmt.Sprintf("judged directory: its manifest names a judge this recipe does not allow: the judge is of the generator's family %q; it must be of another one", inputManifest.Model.Family)},
		{"the first judge reject with one reply too many", judgedKeep, slices.Concat(carried, moreReplies[:1], judgeRejects[1:]), nil,
			fmt.Sprintf("judged directory: rejects.jsonl line %d is not the judge's one reject of a record of the input that it does not keep", inputRejects+1)},
		{"the second judge reject with one reply too many", judgedKeep, slices.Concat(carried, judgeRejects[:1], moreReplies[1:]), nil,
			fmt.Sprintf("judged directory: rejects.jsonl line %d is not the judge's one reject of a record of the input that it does not keep", inputRejects+2)},
		{"the judge's rejects out of record order", judgedKeep, slices.Concat(carried, judgeRejects[1:], judgeRejects[:1]), nil,
			fmt.Sprintf("judged directory: rejects.jsonl line %d is not the judge's one reject of a record of the input that it does not keep", inputRejects+2)},
		{"a reject of the input left out", judgedKeep, slices.Concat(carried[1:], judgeRejects), nil,
			"judged directory: rejects.jsonl line 1 is not line 1 of the input's rejects.jsonl: the judge carries those first, as they are"},
		{"every record kept and no reject at all", inputLines, nil, nil,
			fmt.Sprintf("judged directory: rejects.jsonl has 0 lines, fewer than the input's %d rejects the judge carries", inputRejects)},
		{"a manifest counting one record more than the input's", judgedKeep, judgedRejects, func(m *dataset.Manifest) { m.Counts.Records++; m.Counts.Rejected++ },
			fmt.Sprintf("judged directory: its manifest counts %d records, the input's %d", inputManifest.Counts.Records+1, inputManifest.Counts.Records)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := filepath.Join(t.TempDir(), "crafted")
			m := judgedManifest
			// The counts and the judge's filter line match the data, as the judge's do, unless the case changes them.
			m.Counts.Accepted = len(tc.keep)
			m.Counts.Rejected = m.Counts.Records - m.Counts.Accepted
			m.Filters = judgeFilters(inputManifest, len(inputLines), m.Counts.Rejected-inputRejects)
			if tc.adjust != nil {
				tc.adjust(&m)
			}
			craft(t, dir, dataset.Expect{Recipe: m.Recipe.SHA256, Corpus: m.Corpus.SHA256, Judged: true, Judge: m.Judge}, m, tc.keep, strings.Join(tc.rejects, ""))
			_, err := Calibrate(CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: labels, Judged: dir})
			if tc.want == "" && err != nil || tc.want != "" && (err == nil || err.Error() != tc.want) {
				t.Errorf("err = %v, want %q", err, tc.want)
			}
		})
	}
	t.Run("a manifest that names its seed twice", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "crafted")
		m := judgedManifest
		craft(t, dir, dataset.Expect{Recipe: m.Recipe.SHA256, Corpus: m.Corpus.SHA256, Judged: true, Judge: m.Judge}, m, judgedKeep, strings.Join(judgedRejects, ""))
		file := filepath.Join(dir, "manifest.json")
		text, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		// The second member is the one a decoder keeps: the manifest it reads is the judge's, its bytes are not.
		seed := fmt.Sprintf(`  "seed": %d,`+"\n", m.Seed)
		twice := strings.Replace(string(text), seed, fmt.Sprintf(`  "seed": %d,`+"\n", m.Seed+1)+seed, 1)
		if twice == string(text) {
			t.Fatalf("no seed member in:\n%s", text)
		}
		if err := os.Remove(file); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(file, []byte(twice), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err = Calibrate(CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: labels, Judged: dir})
		if err == nil || err.Error() != notItsManifest {
			t.Errorf("err = %v, want %q", err, notItsManifest)
		}
	})
	t.Run("a judged dataset of another input", func(t *testing.T) {
		// The same recipe over a corpus without its last document: another input, with another manifest.
		other := filepath.Join(t.TempDir(), "other")
		if err := os.MkdirAll(other, 0o755); err != nil {
			t.Fatal(err)
		}
		corpusFile := filepath.Join(filepath.Dir(s.recipe), "corpus.jsonl")
		before, err := os.ReadFile(corpusFile)
		if err != nil {
			t.Fatal(err)
		}
		// Every document but the last, each with its newline.
		lines := strings.SplitAfter(string(before), "\n")
		s.writeCorpus(strings.Join(lines[:len(lines)-2], ""))
		t.Cleanup(func() { s.writeCorpus(string(before)) })
		if _, err := s.runInto(t.Context(), other, s.cache, 4); err != nil {
			t.Fatal(err)
		}
		_, err = Calibrate(CalibrateOptions{Recipe: s.recipe, In: other, Labels: writeLabelsFor(t, other), Judged: s.judged})
		if want := "judged directory: the judged dataset is of another input: its manifest names another input manifest"; err == nil || err.Error() != want {
			t.Errorf("err = %v, want %q", err, want)
		}
		// The first input was generated from the corpus the recipe had before.
		_, err = Calibrate(CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: labels})
		if want := "input directory: the dataset was generated from another corpus than the recipe's is now"; err == nil || err.Error() != want {
			t.Errorf("the input of the old corpus: err = %v, want %q", err, want)
		}
	})
}

func TestCalibrateHoldsAQuoteToItsDocumentsBytes(t *testing.T) {
	s, _, _, _ := judgedSpace(t)
	labels := writeLabelsFor(t, s.out)
	input := files(t, s.out)
	lines := strings.SplitAfter(strings.TrimSuffix(input[0], "\n"), "\n")
	at := slices.IndexFunc(lines, func(line string) bool { return strings.Contains(line, " "+marker+`"`) })
	if at < 0 {
		t.Fatal("no line whose quote ends with the marker")
	}
	document := *decodeLines[signalLine](t, input[0])[at].DocumentID
	// The quote reads the same as the document's passage and is not its bytes; the manifest fits the changed file.
	lines[at] = strings.Replace(lines[at], " "+marker+`"`, "  "+marker+`"`, 1)
	m := manifestOf(t, input[2])
	dir := filepath.Join(t.TempDir(), "crafted")
	craft(t, dir, dataset.Expect{Recipe: m.Recipe.SHA256, Corpus: m.Corpus.SHA256}, m, lines, input[1])
	_, err := Calibrate(CalibrateOptions{Recipe: s.recipe, In: dir, Labels: labels})
	want := fmt.Sprintf("input directory: data.jsonl line %d does not pass the grounded filter: the quote is not in document %q", at+1, document)
	if err == nil || err.Error() != want {
		t.Errorf("err = %v, want %q", err, want)
	}
}

// writeLabelsFor labels the first record of the dataset in dir.
func writeLabelsFor(t *testing.T, dir string) string {
	t.Helper()
	text, err := os.ReadFile(filepath.Join(dir, "data.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	first := calibrationLines(t, string(text))[0]
	return writeLabels(t, fmt.Sprintf(`{"index":%d,"grounded":true,"duplicate_of":null}`+"\n", first.Index))
}

// calibrationLines reads what the test needs of each line of a data.jsonl.
func calibrationLines(t *testing.T, text string) []calibrationLine {
	t.Helper()
	var all []calibrationLine
	for line := range strings.SplitSeq(strings.TrimSuffix(text, "\n"), "\n") {
		var one calibrationLine
		if err := json.Unmarshal([]byte(line), &one); err != nil {
			t.Fatalf("line %q: %v", line, err)
		}
		all = append(all, one)
	}
	return all
}

func TestCalibrateRefusesARecordRecipe(t *testing.T) {
	s := newSpace(t)
	s.write(recipeText("http://127.0.0.1:9", `"seed": 0, "prompt": "Write a job posting.", "per_input": 7`))
	_, err := Calibrate(CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: filepath.Join(t.TempDir(), "labels.jsonl")})
	if want := "calibrate takes a qa recipe: its labels are about qa records"; err == nil || err.Error() != want {
		t.Errorf("err = %v, want %q", err, want)
	}
}

// craft writes a dataset of these lines and rejects under the manifest m: its files match it, whatever they hold.
func craft(t *testing.T, dir string, want dataset.Expect, m dataset.Manifest, keep []string, rejects string) {
	t.Helper()
	out, err := dataset.OpenFor(dir, want)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	w, err := out.Create()
	if err != nil {
		t.Fatal(err)
	}
	for _, line := range keep {
		if err := w.Keep([]byte(strings.TrimSuffix(line, "\n"))); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.CarryRejects(strings.NewReader(rejects)); err != nil {
		t.Fatal(err)
	}
	if err := w.Commit(t.Context(), m); err != nil {
		t.Fatal(err)
	}
}

func TestReadLineUpToItsLimit(t *testing.T) {
	for _, tc := range []struct {
		text  string
		limit int
		want  string
	}{
		{"0123456789\n", 10, ""},
		{"0123456789\n", 9, "is longer than 9 bytes"},
		{"0123456789", 10, "does not end with a newline"},
	} {
		line, err := readLineUpTo(bufio.NewReaderSize(strings.NewReader(tc.text), 16), tc.limit)
		switch {
		case tc.want == "" && (err != nil || string(line) != "0123456789"):
			t.Errorf("%q up to %d: %q, %v", tc.text, tc.limit, line, err)
		case tc.want != "" && (err == nil || err.Error() != tc.want):
			t.Errorf("%q up to %d: %v, want %q", tc.text, tc.limit, err, tc.want)
		}
	}
	if maxRejectLineBytes <= maxLineBytes {
		t.Error("a judge's reject may be longer than a line of data.jsonl")
	}
}

// rejectLine is the line of rejects.jsonl the tool writes for r.
func rejectLine(t *testing.T, r dataset.Reject) string {
	t.Helper()
	var b strings.Builder
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(r); err != nil {
		t.Fatal(err)
	}
	if _, ok := dataset.ParseReject([]byte(strings.TrimSuffix(b.String(), "\n"))); !ok {
		t.Fatalf("not a reject as the tool writes it: %s", b.String())
	}
	return b.String()
}

func TestCalibrateRefusesBridgeNumbersARunWithoutABridgeDoesNotWrite(t *testing.T) {
	s := newQASpace(t)
	s.mustRun(4)
	input := files(t, s.out)
	m := manifestOf(t, input[2])
	first, rest, _ := strings.Cut(input[0], "\n")
	dir := filepath.Join(t.TempDir(), "crafted")
	craft(t, dir, dataset.Expect{Recipe: m.Recipe.SHA256, Corpus: m.Corpus.SHA256}, m,
		append([]string{strings.TrimSuffix(first, "}") + `,"rerank_score":0.5}`}, strings.SplitAfter(strings.TrimSuffix(rest, "\n"), "\n")...), input[1])
	index := calibrationLines(t, first)[0].Index
	_, err := Calibrate(CalibrateOptions{Recipe: s.recipe, In: dir, Labels: writeLabels(t, fmt.Sprintf(`{"index":%d,"grounded":true,"duplicate_of":null}`, index))})
	if want := "input directory: data.jsonl line 1 is not a record this recipe and corpus write"; err == nil || err.Error() != want {
		t.Errorf("err = %v, want %q", err, want)
	}
}

// judgeFilters is the filter lines of a judged manifest: the input's, then the judge's.
func judgeFilters(input dataset.Manifest, judged, rejected int) []dataset.FilterStat {
	return append(slices.Clone(input.Filters), dataset.NewFilterStat("judge", judged, max(rejected, 0)))
}

// judgeReject is the reject the judge writes for the record of this index and line when no reply about it agrees.
func judgeReject(t *testing.T, recipeFile string, index int, raw string) dataset.Reject {
	t.Helper()
	rec, err := recipe.Load(recipeFile)
	if err != nil {
		t.Fatal(err)
	}
	sample := rec.Sample(index)
	record := asRecord(index, sample, []byte(raw))
	reply, asked := `{"reason":"r","answers":true}`, len(sample.Documents)
	if sample.Answerable {
		reply, asked = `{"reason":"r","supported":false}`, 1
	}
	var replies []string
	for n := range asked {
		replies = append(replies, reply)
		record.Judged = append(record.Judged, filter.JudgeReply{DocumentID: sample.Documents[n].ID, Content: reply, FinishReason: "stop"})
	}
	reason, err := (filter.Judge{}).Check(t.Context(), record)
	if err != nil || reason == "" {
		t.Fatalf("the judge keeps record %d: %v", index, err)
	}
	return dataset.Reject{Index: index, Filter: "judge", Reason: reason, Raw: raw, JudgeReplies: replies}
}

func TestJudgeRepliesAboutDocumentsOfTheSameTextAreOne(t *testing.T) {
	// Two documents of the same text are one request, one cached reply: cut off together or not at all.
	same := recipe.Sample{Documents: []corpus.Document{{ID: "a", Text: "the text"}, {ID: "b", Text: "the text"}}}
	other := recipe.Sample{Documents: []corpus.Document{{ID: "a", Text: "the text"}, {ID: "b", Text: "another text"}}}
	answers, not := `{"reason":"r","answers":true}`, `{"reason":"r","answers":false}`
	cutA := `the judge's reply about document "a" does not count: finish_reason is not "stop"`
	for _, tc := range []struct {
		name    string
		sample  recipe.Sample
		replies []string
		reason  string
		want    bool
	}{
		{"the first document decides", same, []string{answers, answers}, `document "a" answers the question`, true},
		{"both cut off", same, []string{answers, answers}, cutA, true},
		{"the second decides only if the first was cut off, which the second would be too", same, []string{answers, answers}, `document "b" answers the question`, false},
		{"one request, two replies", same, []string{not, answers}, `document "b" answers the question`, false},
		{"other texts: the first cut off, the second decides", other, []string{answers, answers}, `document "b" answers the question`, true},
		{"other texts, other replies", other, []string{not, answers}, `document "b" answers the question`, true},
	} {
		r := dataset.Reject{Index: 0, Filter: "judge", Reason: tc.reason, Raw: "{}", JudgeReplies: tc.replies}
		if got := judgeGave(tc.sample, r); got != tc.want {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
}
