package filter

import (
	"context"
	"errors"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/schema"
)

func compiled(t *testing.T, text string) *schema.Schema {
	t.Helper()
	s, err := schema.Compile([]byte(text))
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestComplete(t *testing.T) {
	cases := []struct {
		name          string
		finish, text  string
		wantRejection string
	}{
		{"a finished reply", "stop", `{"a":1}`, ""},
		{"cut off at max_tokens", "length", `{"a":`, `finish_reason is "length", not "stop"`},
		{"no finish reason", "", `{"a":1}`, `finish_reason is "", not "stop"`},
		{"another finish reason", "content_filter", `{"a":1}`, `finish_reason is "content_filter", not "stop"`},
		{"empty content", "stop", "", "content is empty"},
		{"only white space", "stop", " \n\t", "content is empty"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := Complete{}.Check(context.Background(), Record{Content: tc.text, FinishReason: tc.finish})
			if err != nil || got != tc.wantRejection {
				t.Errorf("Check = %q, %v; want %q", got, err, tc.wantRejection)
			}
		})
	}
}

func TestSchema(t *testing.T) {
	f := Schema{Spec: compiled(t, `{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}`)}
	cases := []struct {
		name, text    string
		wantRejection string
	}{
		{"a matching object", `{"a":"x"}`, ""},
		{"white space around it", " {\"a\":\"x\"}\n", ""},
		{"prose", `Here is the record.`, "content is not a single JSON value"},
		{"a cut off object", `{"a":"x`, "content is not a single JSON value"},
		{"two objects", `{"a":"x"}{"a":"y"}`, "content is not a single JSON value"},
		{"an object and prose", `{"a":"x"} Done.`, "content is not a single JSON value"},
		{"a fenced object", "```json\n{\"a\":\"x\"}\n```", "content is not a single JSON value"},
		{"the wrong type", `{"a":1}`, "$.a: type: expected string, got integer"},
		{"a missing property", `{}`, `$: required: property "a" is missing`},
		{"not an object", `["x"]`, "$: type: expected object, got array"},
		// A decoder keeps the last member: without the check this record would pass with "x".
		{"a member twice", `{"a":1,"a":"x"}`, "$.a: duplicate member"},
		{"a member twice in a nested object", `{"a":"x","b":{"c":[{"d":1,"d":2}]}}`, "$.b.c[0].d: duplicate member"},
		{"a number out of range where the schema has no rule", `{"a":"x","n":1e9999999}`, "$.n: number 1e9999999 is out of range"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := f.Check(context.Background(), Record{Content: tc.text, FinishReason: "stop"})
			if err != nil || got != tc.wantRejection {
				t.Errorf("Check = %q, %v; want %q", got, err, tc.wantRejection)
			}
		})
	}
}

func TestSchemaRejectsANumberOutOfRangeWhateverTheKeyword(t *testing.T) {
	for _, spec := range []string{
		`{"type":"number"}`,
		`{"type":"integer"}`,
		`{"type":["number","null"]}`,
		`{"enum":[1,2]}`,
		`{"const":1}`,
		`{"minimum":0}`,
		`{"maximum":10}`,
		`{}`,
	} {
		f := Schema{Spec: compiled(t, spec)}
		for text, want := range map[string]string{
			`1e9999999`:  "$: number 1e9999999 is out of range",
			`1e-9999999`: "$: number 1e-9999999 is out of range",
		} {
			got, err := f.Check(context.Background(), Record{Content: text, FinishReason: "stop"})
			if err != nil || got != want {
				t.Errorf("schema %s, value %s: Check = %q, %v; want %q", spec, text, got, err, want)
			}
		}
	}
	// Under a property the reason names the path, again whatever the rule there.
	for _, spec := range []string{
		`{"properties":{"n":{"type":"number"}}}`,
		`{"properties":{"n":{"minimum":0}}}`,
		`{"additionalProperties":{"type":"integer"}}`,
		`{"type":"object"}`,
	} {
		f := Schema{Spec: compiled(t, spec)}
		got, err := f.Check(context.Background(), Record{Content: `{"n":1e9999999}`, FinishReason: "stop"})
		if want := "$.n: number 1e9999999 is out of range"; err != nil || got != want {
			t.Errorf("schema %s: Check = %q, %v; want %q", spec, got, err, want)
		}
	}
}

func TestSchemaJudgesANumberByItsValueNotItsSpelling(t *testing.T) {
	// The schema has no rule for the number: the range holds for every number in a reply.
	f := Schema{Spec: compiled(t, `{"type":"object"}`)}
	cases := []struct {
		text string
		want string
	}{
		{`{"n":1e400}`, ""},
		{`{"n":10e399}`, ""},
		{`{"n":1e401}`, "$.n: number 1e401 is out of range"},
		{`{"n":10e400}`, "$.n: number 10e400 is out of range"},
		{`{"n":1e-400}`, ""},
		{`{"n":0.1e-399}`, ""},
		{`{"n":1e-401}`, "$.n: number 1e-401 is out of range"},
		{`{"n":0.1e-400}`, "$.n: number 0.1e-400 is out of range"},
		{`{"n":0e999999}`, ""},
		{`{"n":1e1000001}`, "$.n: number 1e1000001 is out of range"},
		{`{"n":10e1000000}`, "$.n: number 10e1000000 is out of range"},
		{`{"n":[1,{"m":-10e400}]}`, "$.n[1].m: number -10e400 is out of range"},
	}
	for _, tc := range cases {
		got, err := f.Check(context.Background(), Record{Content: tc.text, FinishReason: "stop"})
		if err != nil || got != tc.want {
			t.Errorf("%s: Check = %q, %v; want %q", tc.text, got, err, tc.want)
		}
	}
}

func TestSchemaRejectsNestingDeeperThan512Levels(t *testing.T) {
	f := Schema{Spec: compiled(t, `{"type":"object"}`)}
	nested := func(arrays int) string {
		return `{"a":` + strings.Repeat("[", arrays) + strings.Repeat("]", arrays) + `}`
	}
	// The object is the first level.
	if got, err := f.Check(context.Background(), Record{Content: nested(511), FinishReason: "stop"}); err != nil || got != "" {
		t.Errorf("512 levels: Check = %q, %v; want the record accepted", got, err)
	}
	const want = "arrays and objects are nested deeper than 512 levels"
	if got, err := f.Check(context.Background(), Record{Content: nested(512), FinishReason: "stop"}); err != nil || got != want {
		t.Errorf("513 levels: Check = %q, %v; want %q", got, err, want)
	}
}

// allocated is the number of bytes the call allocates, freed or not.
func allocated(call func()) uint64 {
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	call()
	runtime.ReadMemStats(&after)
	return after.TotalAlloc - before.TotalAlloc
}

func TestLongNameAboveDeepNestingIsCheckedWithoutCopyingThePath(t *testing.T) {
	f := Schema{Spec: compiled(t, `{"type":"object"}`)}
	// A path built at each of the 400 levels would copy the name 400 times: 100 MiB.
	const limit = 16 << 20
	name := strings.Repeat("n", 256<<10)
	accepted := `{"` + name + `":` + strings.Repeat("[", 400) + strings.Repeat("]", 400) + `}`
	var reason string
	var err error
	bytes := allocated(func() {
		reason, err = f.Check(context.Background(), Record{Content: accepted, FinishReason: "stop"})
	})
	if err != nil || reason != "" {
		t.Fatalf("Check = %.80q, %v; want the record accepted", reason, err)
	}
	if bytes > limit {
		t.Errorf("checking the record allocated %d bytes, want at most %d", bytes, limit)
	}

	// With an error at the bottom the path is formatted, once.
	rejected := `{"` + name + `":` + strings.Repeat("[", 399) + `[{"d":1,"d":2}]` + strings.Repeat("]", 399) + `}`
	bytes = allocated(func() {
		reason, err = f.Check(context.Background(), Record{Content: rejected, FinishReason: "stop"})
	})
	if want := "$." + name + strings.Repeat("[0]", 400) + ".d: duplicate member"; err != nil || reason != want {
		t.Fatalf("Check = %.20q...%.60q, %v; want the path to the member", reason, reason[max(0, len(reason)-60):], err)
	}
	if bytes > limit {
		t.Errorf("rejecting the record allocated %d bytes, want at most %d", bytes, limit)
	}
}

type recording struct {
	name string
	seen *[]int
	err  error
}

func (r recording) Name() string { return r.name }

func (r recording) Check(_ context.Context, rec Record) (string, error) {
	*r.seen = append(*r.seen, rec.Index)
	return "", r.err
}

func TestChainStopsAtTheFirstRejectionAndCounts(t *testing.T) {
	var reachedTheEnd []int
	chain := NewChain(
		Complete{},
		Schema{Spec: compiled(t, `{"type":"object"}`)},
		recording{name: "last", seen: &reachedTheEnd},
	)
	records := []Record{
		{Index: 0, Content: `{}`, FinishReason: "stop"},
		{Index: 1, Content: `{`, FinishReason: "length"},
		{Index: 2, Content: `[]`, FinishReason: "stop"},
		{Index: 3, Content: `{"a":1}`, FinishReason: "stop"},
		{Index: 4, Content: ``, FinishReason: "stop"},
	}
	want := []Verdict{
		{},
		{Filter: "complete", Reason: `finish_reason is "length", not "stop"`},
		{Filter: "schema", Reason: "$: type: expected object, got array"},
		{},
		{Filter: "complete", Reason: "content is empty"},
	}
	for i, r := range records {
		got, err := chain.Apply(context.Background(), r)
		if err != nil {
			t.Fatal(err)
		}
		if got != want[i] {
			t.Errorf("record %d: verdict %+v, want %+v", i, got, want[i])
		}
		if got.Accepted() != (want[i].Filter == "") {
			t.Errorf("record %d: Accepted() = %v", i, got.Accepted())
		}
	}
	wantStats := []Stat{
		{Name: "complete", Checked: 5, Rejected: 2},
		{Name: "schema", Checked: 3, Rejected: 1},
		{Name: "last", Checked: 2, Rejected: 0},
	}
	if got := chain.Stats(); !reflect.DeepEqual(got, wantStats) {
		t.Errorf("stats %+v, want %+v", got, wantStats)
	}
	if !reflect.DeepEqual(reachedTheEnd, []int{0, 3}) {
		t.Errorf("the last filter saw records %v, want only the ones the others accepted: [0 3]", reachedTheEnd)
	}
}

func TestChainReportsAFilterThatCouldNotRun(t *testing.T) {
	var seen []int
	chain := NewChain(recording{name: "grounded", seen: &seen, err: errors.New("bridge is down")})
	_, err := chain.Apply(context.Background(), Record{Content: `{}`, FinishReason: "stop"})
	if err == nil || err.Error() != "filter grounded: bridge is down" {
		t.Errorf("err = %v", err)
	}
	if got := chain.Stats(); got[0].Checked != 0 || got[0].Rejected != 0 {
		t.Errorf("a check that failed was counted: %+v", got)
	}
}
