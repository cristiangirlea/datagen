package filter

import (
	"context"
	"reflect"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/corpus"
	"github.com/cristiangirlea/datagen/internal/qa"
	"github.com/cristiangirlea/datagen/internal/schema"
)

// marker stands for a document's text, which no reason may repeat.
const marker = "OSPREY-MARKER-2290"

var door = &corpus.Document{ID: "door", Text: "The red door opens at nine. " + marker + " It closes at five."}

func TestGrounded(t *testing.T) {
	const notIn = `the quote is not in document "door"`
	// exact is the reason for a dataset already written, where only the document's own bytes pass.
	cases := []struct {
		name  string
		quote string
		want  string
		exact string
	}{
		{"a passage of the document", "The red door opens at nine.", "", ""},
		{"the whole document", door.Text, "", ""},
		{"one character", "n", "", ""},
		{"other spacing", "The red door  opens at nine.", "", notIn},
		{"a line break for a space, and white space around", "\tThe red door opens\nat nine. ", "", notIn},
		{"other marks", "The red door \u2014 so the sign says \u2014 opens at \u201cnine\u201d", notIn, notIn},
		{"Markdown marks", "The **red** door opens at `nine`.", "", notIn},
		{"other capitals", "the red door opens at nine.", notIn, notIn},
		{"a paraphrase", "The red door opens at nine o'clock.", notIn, notIn},
		{"two passages joined", "The red door opens at nine. It closes at five.", notIn, notIn},
		{"only white space, not as the document has it", " \n", notIn, notIn},
	}
	for _, tc := range cases {
		reply := string(qa.Record{Answerable: true, DocumentIDs: []string{"x"}, Reply: qa.Reply{Question: "When?", Answer: "At nine.", Quote: tc.quote}}.Line())
		for _, g := range []Grounded{{}, {Exact: true}} {
			want := tc.want
			if g.Exact {
				want = tc.exact
			}
			got, err := g.Check(context.Background(), Record{Content: reply, FinishReason: "stop", Document: door})
			if err != nil || got != want {
				t.Errorf("%s, exact %v: reason %q, %v; want %q", tc.name, g.Exact, got, err, want)
			}
			if strings.Contains(got, marker) || (want != "" && strings.Contains(got, tc.quote)) {
				t.Errorf("%s, exact %v: the reason repeats the document or the quote: %q", tc.name, g.Exact, got)
			}
		}
	}
	// The marks of a document are equal to the plain ones of a quote, for a run and not for a dataset already written.
	sign := &corpus.Document{ID: "sign", Text: "The sign says \u201cback soon\u201d \u2013 in chalk."}
	plain := `{"question":"What?","answer":"Back soon.","quote":"says \"back soon\" - in chalk"}`
	if got, err := (Grounded{}).Check(context.Background(), Record{Content: plain, Document: sign}); err != nil || got != "" {
		t.Errorf("plain marks for the document's: %q, %v", got, err)
	}
	if got, err := (Grounded{Exact: true}).Check(context.Background(), Record{Content: plain, Document: sign}); err != nil || got != `the quote is not in document "sign"` {
		t.Errorf("plain marks for the document's, in a dataset already written: %q, %v", got, err)
	}
	// A quote spelled with escapes is compared by its value.
	escaped := `{"question":"When?","answer":"At nine.","quote":"The red d\u006for opens"}`
	if got, err := (Grounded{}).Check(context.Background(), Record{Content: escaped, Document: door}); err != nil || got != "" {
		t.Errorf("an escaped quote: %q, %v", got, err)
	}
	if _, err := (Grounded{}).Check(context.Background(), Record{Content: `not a reply`, Document: door}); err == nil {
		t.Error("a reply that never passed the schema filter gave no error")
	}
}

func TestDuplicate(t *testing.T) {
	d := NewDuplicate()
	check := func(index int, question string) string {
		t.Helper()
		content := `{"question":` + question + `}`
		reason, err := d.Check(context.Background(), Record{Index: index, Content: content, FinishReason: "stop"})
		if err != nil {
			t.Fatal(err)
		}
		return reason
	}
	for index, tc := range []struct {
		question string
		want     string
	}{
		{`"When does the door open?"`, ""},
		{`"When does the door close?"`, ""},
		{`"When does the door open?"`, "the question is that of record 0"},
		{`"when does the door open?"`, ""},
		{`"When does the door open? "`, ""},
		// The same bytes, spelled with an escape.
		{`"When does the d\u006for close?"`, "the question is that of record 1"},
		// Still the first record, not the duplicate that was rejected.
		{`"When does the door open?"`, "the question is that of record 0"},
	} {
		if got := check(index, tc.question); got != tc.want {
			t.Errorf("record %d: reason %q, want %q", index, got, tc.want)
		}
	}
}

func TestCompleteRejectsAnAnswerThatStopsBeforeItsContent(t *testing.T) {
	reply := func(answer string) string {
		return string(qa.Record{Answerable: true, DocumentIDs: []string{"x"}, Reply: qa.Reply{Question: "How:", Answer: answer, Quote: "ends so:"}}.Line())
	}
	cases := []struct {
		name    string
		content string
		stops   bool
	}{
		{"a colon at the end", reply("Run this command:"), true},
		{"a colon and white space at the end", reply("Run this command:\n\n "), true},
		{"an open code block", reply("Add this:\n\n```php\n$this->app->bind("), true},
		{"a second code block left open", reply("```sh\na\n```\nThen:\n```sh\nb"), true},
		{"a closed code block", reply("Run this:\n\n```sh\nmake\n```"), false},
		{"a closed code block in a list", reply("- ```sh\n  make\n  ```"), false},
		{"a code block that prints backticks", reply("```sh\nprintf '%s' '```'\n```"), false},
		{"an open code block that prints backticks", reply("```sh\nprintf '%s' '```'\n"), true},
		{"a longer fence with a shorter one inside, left open", reply("````md\n```\nmake"), true},
		{"a colon inside", reply("Two things: a door and a lamp."), false},
		{"a colon in code", reply("Its name is `port:`"), false},
		{"a question and a quote that end with a colon", reply("At nine."), false},
		{"an earlier answer of a conversation", `{"history":[{"question":"Q","answer":"As follows:","quote":"q"}],"question":"R","answer":"At nine.","quote":"q"}`, true},
		{"a conversation of whole answers", `{"history":[{"question":"Q","answer":"At nine.","quote":"q"}],"question":"R","answer":"At five.","quote":"q"}`, false},
		// The schema filter says what is wrong with these.
		{"not a reply", `{"answer":"As follows:"`, false},
		{"no question", `{"answer":"As follows:"}`, false},
	}
	for _, tc := range cases {
		want := ""
		if tc.stops {
			want = "an answer stops before the content it announces"
		}
		r := Record{Content: tc.content, FinishReason: "stop", Document: door}
		if got, err := (Complete{Quiet: true}).Check(context.Background(), r); err != nil || got != want {
			t.Errorf("%s: reason %q, %v; want %q", tc.name, got, err, want)
		}
		// A conversation whose final question is to have no answer has answers only in its history.
		r.Document, r.HistoryDocument = nil, door
		if !strings.Contains(tc.content, `"history"`) {
			want = ""
		}
		if got, err := (Complete{Quiet: true}).Check(context.Background(), r); err != nil || got != want {
			t.Errorf("%s, history only: reason %q, %v; want %q", tc.name, got, err, want)
		}
		// A record that was not written from a document has no answer to look at.
		r.HistoryDocument = nil
		if got, err := (Complete{Quiet: true}).Check(context.Background(), r); err != nil || got != "" {
			t.Errorf("%s, no document: reason %q, %v; want none", tc.name, got, err)
		}
	}
}

func TestQAChainCountsOnlyWhatAFilterChecked(t *testing.T) {
	perRecord := func(index int) *schema.Schema {
		if index%2 == 1 {
			return qa.Unanswerable
		}
		return qa.Answerable
	}
	chain := NewChain(Complete{Quiet: true}, Schema{For: perRecord, Quiet: true}, Grounded{}, NewDuplicate())
	records := []Record{
		{Index: 0, Content: `{"question":"Q0","answer":"A","quote":"at nine"}`, Document: door},
		{Index: 1, Content: `{"question":"Q1"}`},
		{Index: 2, Content: `{"question":"Q2","answer":"A","quote":"at ten"}`, Document: door},
		// The schema of an unanswerable record has no answer.
		{Index: 3, Content: `{"question":"Q3","answer":"A","quote":"at nine"}`},
		// And that of an answerable one needs it.
		{Index: 4, Content: `{"question":"Q4"}`, Document: door},
		{Index: 5, Content: `{"question":"Q1"}`},
		{Index: 6, Content: `{"question":"Q0","answer":"B","quote":"at five"}`, Document: door},
		// Rejected before the duplicate filter: its question is not one an accepted record asks.
		{Index: 7, Content: `{"question":"Q2"}`},
	}
	want := []Verdict{
		{}, {},
		{Filter: "grounded", Reason: `the quote is not in document "door"`},
		{Filter: "schema", Reason: "content does not fit the schema"},
		{Filter: "schema", Reason: "content does not fit the schema"},
		{Filter: "duplicate", Reason: "the question is that of record 1"},
		{Filter: "duplicate", Reason: "the question is that of record 0"},
		{},
	}
	for i, r := range records {
		r.FinishReason = "stop"
		got, err := chain.Apply(context.Background(), r)
		if err != nil {
			t.Fatal(err)
		}
		if got != want[i] {
			t.Errorf("record %d: verdict %+v, want %+v", i, got, want[i])
		}
		// Every reason of the chain is one its filter is known to give for that record.
		if earlier := func(index int) bool { return index < i && want[index].Accepted() }; !got.Accepted() && !CanGive(got.Filter, got.Reason, r.Document, false, earlier) {
			t.Errorf("record %d: CanGive does not know the %s filter's reason %q", i, got.Filter, got.Reason)
		}
	}
	// Grounded checked the three answerable records that reached it, not the unanswerable ones.
	wantStats := []Stat{
		{Name: "complete", Checked: 8},
		{Name: "schema", Checked: 8, Rejected: 2},
		{Name: "grounded", Checked: 3, Rejected: 1},
		{Name: "duplicate", Checked: 5, Rejected: 2},
	}
	if got := chain.Stats(); !reflect.DeepEqual(got, wantStats) {
		t.Errorf("stats %+v, want %+v", got, wantStats)
	}
}

func TestJudge(t *testing.T) {
	said := func(id, content string) JudgeReply {
		return JudgeReply{DocumentID: id, Content: content, FinishReason: "stop"}
	}
	const (
		yes, no       = `{"reason":"r","answers":true}`, `{"reason":"r","answers":false}`
		notSupported  = `the judge does not find the answer supported by document "door"`
		doesNotCount  = `the judge's reply about document "door" does not count: `
		lampNotCounts = `the judge's reply about document "lamp" does not count: `
	)
	cases := []struct {
		name       string
		answerable bool
		replies    []JudgeReply
		want       string
	}{
		{"supported", true, []JudgeReply{said("door", `{"reason":"r","supported":true}`)}, ""},
		{"supported, with spaces", true, []JudgeReply{said("door", "{ \"reason\" : \"r\",\n\"supported\" :\ttrue }\n")}, ""},
		{"not supported", true, []JudgeReply{said("door", `{"reason":"r","supported":false}`)}, notSupported},
		{"cut off", true, []JudgeReply{{DocumentID: "door", Content: `{"reason":"r","supported":tr`, FinishReason: "length"}}, doesNotCount + `finish_reason is not "stop"`},
		{"cut off after a whole verdict", true, []JudgeReply{{DocumentID: "door", Content: `{"reason":"r","supported":true}`, FinishReason: "length"}}, doesNotCount + `finish_reason is not "stop"`},
		{"empty", true, []JudgeReply{said("door", "")}, doesNotCount + "content is empty"},
		{"prose", true, []JudgeReply{said("door", "Yes, it is supported: true.")}, doesNotCount + "content is not a single JSON value"},
		{"true as text", true, []JudgeReply{said("door", `{"reason":"r","supported":"true"}`)}, doesNotCount + "content does not fit the schema"},
		{"the other verdict", true, []JudgeReply{said("door", `{"reason":"r","answers":false}`)}, doesNotCount + "content does not fit the schema"},
		{"one more member", true, []JudgeReply{said("door", `{"reason":"r","supported":true,"confidence":1}`)}, doesNotCount + "content does not fit the schema"},
		{"the verdict twice", true, []JudgeReply{said("door", `{"reason":"r","supported":false,"supported":true}`)}, doesNotCount + "content has a member twice"},
		{"no reason", true, []JudgeReply{said("door", `{"supported":true}`)}, doesNotCount + "content does not fit the schema"},
		{"an empty reason", true, []JudgeReply{said("door", `{"reason":"","supported":true}`)}, doesNotCount + "content does not fit the schema"},
		{"a reason of spaces", true, []JudgeReply{said("door", `{"reason":"  ","supported":true}`)}, doesNotCount + "its reason is blank"},
		{"a reason of escaped blanks", true, []JudgeReply{said("door", `{"reason":"\t\n\u00a0\u2003","supported":true}`)}, doesNotCount + "its reason is blank"},
		{"a reason between blanks", true, []JudgeReply{said("door", `{"reason":" \n r ","supported":true}`)}, ""},
		{"the reason twice", true, []JudgeReply{said("door", `{"reason":"r","reason":"s","supported":true}`)}, doesNotCount + "content has a member twice"},
		{"the verdict before its reason", true, []JudgeReply{said("door", `{"supported":true,"reason":"r"}`)}, doesNotCount + "it gives a verdict before its reason"},
		{"a document's verdict before its reason", false, []JudgeReply{said("door", `{"answers":false,"reason":"r"}`)}, doesNotCount + "it gives a verdict before its reason"},
		{"cut off in its reason", true, []JudgeReply{{DocumentID: "door", Content: `{"reason":"The question asks`, FinishReason: "length"}}, doesNotCount + `finish_reason is not "stop"`},
		{"a reason that says otherwise", true, []JudgeReply{said("door", `{"reason":"Supported: true.","supported":false}`)}, notSupported},
		{"no reason for a document", false, []JudgeReply{said("door", `{"answers":false}`)}, doesNotCount + "content does not fit the schema"},
		{"no document answers", false, []JudgeReply{said("door", no), said("lamp", no)}, ""},
		{"the second document answers", false, []JudgeReply{said("door", no), said("lamp", yes)}, `document "lamp" answers the question`},
		{"both answer", false, []JudgeReply{said("door", yes), said("lamp", yes)}, `document "door" answers the question`},
		{"the only document answers", false, []JudgeReply{said("door", yes)}, `document "door" answers the question`},
		{"a reply that does not count, and no answer", false, []JudgeReply{said("door", no), {DocumentID: "lamp", Content: `{"reason":"r","answers":fal`, FinishReason: "length"}}, lampNotCounts + `finish_reason is not "stop"`},
		{"a reply that does not count before an answer", false, []JudgeReply{said("door", `{"reason":"r","answers":"no"}`), said("lamp", yes)}, `document "lamp" answers the question`},
		{"two replies that do not count", false, []JudgeReply{said("door", ""), said("lamp", "[]")}, doesNotCount + "content is empty"},
		{"the other verdict for a document", false, []JudgeReply{said("door", `{"reason":"r","supported":false}`)}, doesNotCount + "content does not fit the schema"},
	}
	for _, tc := range cases {
		r := Record{Index: 3, Content: `{"index":3}`, Judged: tc.replies}
		if tc.answerable {
			r.Document = door
		}
		got, err := Judge{}.Check(context.Background(), r)
		if err != nil || got != tc.want {
			t.Errorf("%s: reason %q, %v; want %q", tc.name, got, err, tc.want)
		}
	}
	if _, err := (Judge{}).Check(context.Background(), Record{Document: door}); err == nil {
		t.Error("an answerable record without a judge reply gave no error")
	}
	if _, err := (Judge{}).Check(context.Background(), Record{Document: door, Judged: []JudgeReply{said("door", `{"reason":"r","supported":true}`), said("lamp", `{"reason":"r","supported":true}`)}}); err == nil {
		t.Error("an answerable record with two judge replies gave no error")
	}
	if _, err := (Judge{}).Check(context.Background(), Record{}); err == nil {
		t.Error("an unanswerable record without a judge reply gave no error")
	}
}

func TestQuietReasonsRepeatNothingOfTheReply(t *testing.T) {
	// What a reply can put where a reason would repeat it: a finish reason, a member name, a path, a number.
	const echoed = "REPLY-ECHO-6017"
	cases := []struct {
		name    string
		content string
		finish  string
		filter  string
		want    string
	}{
		{"a finish reason of the server's", `{"question":"Q"}`, echoed, "complete", `finish_reason is not "stop"`},
		{"no content", " \n", "stop", "complete", "content is empty"},
		{"prose", echoed, "stop", "schema", "content is not a single JSON value"},
		{"a member the schema does not have", `{"question":"Q","` + echoed + `":1}`, "stop", "schema", "content does not fit the schema"},
		{"a member twice", `{"` + echoed + `":1,"` + echoed + `":2}`, "stop", "schema", "content has a member twice"},
		{"a known member twice", `{"question":"Q","question":"` + echoed + `"}`, "stop", "schema", "content has a member twice"},
		{"a number out of range under a name of the reply", `{"` + echoed + `":1e999}`, "stop", "schema", "content has a number out of range"},
		{"a value of another type", `{"question":["` + echoed + `"]}`, "stop", "schema", "content does not fit the schema"},
		{"nested too deep", strings.Repeat("[", 600) + strings.Repeat("]", 600), "stop", "schema", "arrays and objects are nested deeper than 512 levels"},
	}
	for _, tc := range cases {
		r := Record{Content: tc.content, FinishReason: tc.finish}
		quiet, err := NewChain(Complete{Quiet: true}, Schema{Spec: qa.Unanswerable, Quiet: true}).Apply(context.Background(), r)
		if err != nil || quiet != (Verdict{Filter: tc.filter, Reason: tc.want}) {
			t.Errorf("%s: verdict %+v, %v; want the %s filter's %q", tc.name, quiet, err, tc.filter, tc.want)
		}
		// Every reason a quiet filter gives is one it is known to give.
		if !CanGive(quiet.Filter, quiet.Reason, nil, false, func(int) bool { return false }) {
			t.Errorf("%s: CanGive does not know the %s filter's reason %q", tc.name, quiet.Filter, quiet.Reason)
		}
		// The judge's reply is read the same way.
		judged, err := Judge{}.Check(context.Background(), Record{Judged: []JudgeReply{{DocumentID: "door", Content: tc.content, FinishReason: tc.finish}}})
		if want := `the judge's reply about document "door" does not count: ` + tc.want; err != nil || judged != want {
			t.Errorf("%s: the judge filter's reason %q, %v; want %q", tc.name, judged, err, want)
		}
		// A record recipe's reason is as it was, with the reply's own words where it had them.
		plain, err := NewChain(Complete{}, Schema{Spec: qa.Unanswerable}).Apply(context.Background(), r)
		if err != nil || plain.Filter != tc.filter {
			t.Errorf("%s: without Quiet: verdict %+v, %v", tc.name, plain, err)
		}
		if strings.Contains(tc.content+tc.finish, echoed) && tc.name != "prose" && !strings.Contains(plain.Reason, echoed) && !strings.Contains(plain.Reason, "question") {
			t.Errorf("%s: without Quiet the reason is %q, want it to name what the reply holds", tc.name, plain.Reason)
		}
	}
}

func TestCanGive(t *testing.T) {
	// Records 0 and 2 were accepted before the one the reason is of.
	accepted := func(index int) bool { return index == 0 || index == 2 }
	cases := []struct {
		name     string
		filter   string
		reason   string
		document *corpus.Document
		want     bool
	}{
		{"a cut-off reply", "complete", `finish_reason is not "stop"`, door, true},
		{"an empty reply", "complete", "content is empty", nil, true},
		{"an unfinished answer", "complete", "an answer stops before the content it announces", door, true},
		{"an unfinished answer, of a record that has none", "complete", "an answer stops before the content it announces", nil, false},
		{"a reply that does not fit", "schema", "content does not fit the schema", door, true},
		{"the record's document", "grounded", `the quote is not in document "door"`, door, true},
		{"an earlier accepted record", "duplicate", "the question is that of record 2", nil, true},
		{"the first record", "duplicate", "the question is that of record 0", door, true},

		{"text of another origin", "complete", marker, door, false},
		{"a fixed phrase and more", "complete", "content is empty. " + marker, door, false},
		{"the finish reason a record recipe is told", "complete", `finish_reason is "length", not "stop"`, door, false},
		{"another filter's phrase", "complete", "content does not fit the schema", door, false},
		{"a schema error of a record recipe", "schema", `$: required: property "question" is missing`, door, false},
		{"a document the record was not written from", "grounded", `the quote is not in document "lamp"`, door, false},
		{"a document, of a record that has none", "grounded", `the quote is not in document "door"`, nil, false},
		{"the document's id unquoted", "grounded", "the quote is not in document door", door, false},
		{"a record that was not accepted", "duplicate", "the question is that of record 1", nil, false},
		{"a record index with a sign", "duplicate", "the question is that of record +2", nil, false},
		{"a record index with a zero in front", "duplicate", "the question is that of record 02", nil, false},
		{"a record index and more", "duplicate", "the question is that of record 2 " + marker, nil, false},
		{"no record index", "duplicate", "the question is that of record ", nil, false},
		{"a reason of the judge", "judge", `document "door" answers the question`, door, false},
		{"a filter no run has", "length", "content is empty", door, false},
	}
	for _, tc := range cases {
		if got := CanGive(tc.filter, tc.reason, tc.document, false, accepted); got != tc.want {
			t.Errorf("%s: CanGive(%q, %q) = %v, want %v", tc.name, tc.filter, tc.reason, got, tc.want)
		}
	}
}

func TestAVerdictOfAConversationBeforeItsReasonDoesNotCount(t *testing.T) {
	for content, want := range map[string]string{
		`{"reason":"r","supported":true,"answers":false}`: "",
		`{"reason":"r","answers":false,"supported":true}`: "",
		`{"supported":true,"answers":false,"reason":"r"}`: `the judge's reply about document "door" does not count: it gives a verdict before its reason`,
		`{"supported":true,"reason":"r","answers":false}`: `the judge's reply about document "door" does not count: it gives a verdict before its reason`,
	} {
		r := Record{HistoryDocument: door, Judged: []JudgeReply{{DocumentID: "door", Content: content, FinishReason: "stop"}}}
		if got, err := (Judge{}).Check(context.Background(), r); err != nil || got != want {
			t.Errorf("%s: reason %q, %v; want %q", content, got, err, want)
		}
	}
}
