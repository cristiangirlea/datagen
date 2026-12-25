package qa

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/schema"
)

func TestHistoryBound(t *testing.T) {
	allocations := func(n int) float64 {
		line := []byte(`{"index":1,"history":[` + strings.Repeat(`{},`, n-1) + `{}]}`)
		return testing.AllocsPerRun(3, func() {
			if _, _, err := ParseLine(line); err == nil {
				t.Fatal("accepted oversized history")
			}
		})
	}
	if allocations(10000) > allocations(MaxTurns)+2 {
		t.Fatal("excess exchanges caused additional allocations")
	}
}

func TestQueryUsesOnlyChatMessages(t *testing.T) {
	r := Reply{History: History{{Question: "When?", Answer: "Today", Quote: "Today"}}, Question: "Why?", Answer: "A", Quote: "A"}
	original := r.Query()
	r.History[0].Quote, r.Answer, r.Quote = "Today at noon", "B", "B"
	if r.Query() != original {
		t.Fatal("the key includes evidence or the final answer")
	}
	r.History[0].Answer = "Tomorrow"
	if r.Query() == original {
		t.Fatal("the key ignores the earlier answer")
	}
}

func TestLine(t *testing.T) {
	categories := []Choice{{"type", "a <factual> question"}, {"persona", "a visitor"}}
	answerable := Record{Index: 3, Answerable: true, DocumentIDs: []string{"lamp & hours"}, Categories: categories,
		Reply: Reply{Question: "When is the lamp lit?", Answer: "Before sunset.", Quote: "lit \"thirty\" minutes\nbefore sunset"}}
	// The categories in the recipe's order, not sorted; no HTML escapes.
	want := `{"index":3,"answerable":true,"document_id":"lamp & hours","document_ids":["lamp & hours"],"categories":{"type":"a <factual> question","persona":"a visitor"},"question":"When is the lamp lit?","answer":"Before sunset.","quote":"lit \"thirty\" minutes\nbefore sunset"}`
	if got := string(answerable.Line()); got != want {
		t.Errorf("an answerable record:\n got %s\nwant %s", got, want)
	}

	// The reply of an unanswerable record has only a question, whatever the struct holds.
	unanswerable := Record{Index: 4, DocumentIDs: []string{"a", "b"}, Reply: Reply{Question: "Who built it?", Answer: "ignored", Quote: "ignored"}}
	want = `{"index":4,"answerable":false,"document_id":null,"document_ids":["a","b"],"categories":{},"question":"Who built it?"}`
	if got := string(unanswerable.Line()); got != want {
		t.Errorf("an unanswerable record:\n got %s\nwant %s", got, want)
	}

	for _, record := range []Record{answerable, unanswerable} {
		line := record.Line()
		if !json.Valid(line) {
			t.Fatalf("not JSON: %s", line)
		}
		index, reply, err := ParseLine(line)
		if err != nil || index != record.Index || reply.Question != record.Reply.Question {
			t.Errorf("ParseLine(%s) = %d, %+v, %v", line, index, reply, err)
		}
		if record.Answerable && !reflect.DeepEqual(reply, record.Reply) {
			t.Errorf("the reply read back is %+v, want %+v", reply, record.Reply)
		}
	}
	for _, line := range []string{``, `[]`, `{"question":"no index"}`, `{"index":"3"}`, `not JSON`} {
		if _, _, err := ParseLine([]byte(line)); err == nil {
			t.Errorf("ParseLine(%q) gave no error", line)
		}
	}
}

func TestSchemas(t *testing.T) {
	cases := []struct {
		name    string
		spec    *schema.Schema
		content string
		fits    bool
	}{
		{"an answerable reply", Answerable, `{"question":"q","answer":"a","quote":"c"}`, true},
		{"an empty quote", Answerable, `{"question":"q","answer":"a","quote":""}`, false},
		{"no quote", Answerable, `{"question":"q","answer":"a"}`, false},
		{"a document id from the model", Answerable, `{"question":"q","answer":"a","quote":"c","document_id":"x"}`, false},
		{"an unanswerable reply", Unanswerable, `{"question":"q"}`, true},
		{"an answer to an unanswerable question", Unanswerable, `{"question":"q","answer":"a"}`, false},
		{"an empty question", Unanswerable, `{"question":""}`, false},
		{"supported", Supported, `{"reason":"r","supported":false}`, true},
		{"supported as text", Supported, `{"reason":"r","supported":"true"}`, false},
		{"supported with one more member", Supported, `{"reason":"r","supported":true,"why":"x"}`, false},
		{"answers", Answers, `{"reason":"r","answers":true}`, true},
		{"supported without a reason", Supported, `{"supported":true}`, false},
		{"answers without a reason", Answers, `{"answers":true}`, false},
		{"a conversation's verdict", ContextVerdict, `{"reason":"r","supported":true,"answers":false}`, true},
		{"a conversation's verdict without a reason", ContextVerdict, `{"supported":true,"answers":false}`, false},
		{"the other verdict's member", Answers, `{"reason":"r","supported":true}`, false},
	}
	for _, tc := range cases {
		value, err := schema.Decode([]byte(tc.content))
		if err != nil {
			t.Fatal(err)
		}
		if err := tc.spec.Validate(value); (err == nil) != tc.fits {
			t.Errorf("%s: Validate(%s) = %v, want fits = %v", tc.name, tc.content, err, tc.fits)
		}
	}
	if _, err := ParseReply(`{"question":"q","answer":"a","quote":"c"}`); err != nil {
		t.Errorf("ParseReply of a reply: %v", err)
	}
	if _, err := ParseReply(`{"answer":"a"}`); err == nil {
		t.Error("ParseReply accepted a reply without a question")
	}
}

func TestLineWithSignals(t *testing.T) {
	score, similarity := 0.3125, 0.7216878364870323
	answerable := Record{Index: 3, Answerable: true, DocumentIDs: []string{"lamp"}, Reply: Reply{Question: "Q?", Answer: "A.", Quote: "C"},
		Signals: Signals{Rerank: &score, Nearest: &Nearest{Index: 1, Similarity: similarity}}}
	// The numbers come last, so a line without them is this line cut before them.
	want := `{"index":3,"answerable":true,"document_id":"lamp","document_ids":["lamp"],"categories":{},"question":"Q?","answer":"A.","quote":"C","rerank_score":0.3125,"nearest_similarity":0.7216878364870323,"nearest_index":1}`
	if got := string(answerable.Line()); got != want {
		t.Errorf("got  %s\nwant %s", got, want)
	}
	// Each member only when there is a number for it.
	first := Record{Index: 0, Answerable: true, DocumentIDs: []string{"lamp"}, Reply: Reply{Question: "Q?", Answer: "A.", Quote: "C"}, Signals: Signals{Rerank: &score}}
	if got, want := string(first.Line()), `{"index":0,"answerable":true,"document_id":"lamp","document_ids":["lamp"],"categories":{},"question":"Q?","answer":"A.","quote":"C","rerank_score":0.3125}`; got != want {
		t.Errorf("got  %s\nwant %s", got, want)
	}
	unanswerable := Record{Index: 5, DocumentIDs: []string{"a", "b"}, Reply: Reply{Question: "Q?"}, Signals: Signals{Nearest: &Nearest{Index: 4, Similarity: -0.5}}}
	if got, want := string(unanswerable.Line()), `{"index":5,"answerable":false,"document_id":null,"document_ids":["a","b"],"categories":{},"question":"Q?","nearest_similarity":-0.5,"nearest_index":4}`; got != want {
		t.Errorf("got  %s\nwant %s", got, want)
	}
	// Read back, and the line it gives is the same bytes.
	for _, record := range []Record{answerable, first, unanswerable} {
		line := record.Line()
		signals, err := ParseSignals(line)
		if err != nil {
			t.Fatal(err)
		}
		again := record
		again.Signals = signals
		if string(again.Line()) != string(line) {
			t.Errorf("the line read back differs:\n%s\n%s", again.Line(), line)
		}
		// The members that were there before are read as before.
		if index, _, err := ParseLine(line); err != nil || index != record.Index {
			t.Errorf("ParseLine(%s) = %d, %v", line, index, err)
		}
	}
	if s, err := ParseSignals([]byte(`{"index":1,"question":"Q?"}`)); err != nil || s.Rerank != nil || s.Nearest != nil {
		t.Errorf("a line without numbers: %+v, %v", s, err)
	}
	for _, line := range []string{`{"nearest_index":1}`, `{"nearest_similarity":0.5}`, `{"rerank_score":"0.5"}`, `{"nearest_index":1.5,"nearest_similarity":0.5}`, `[]`, ``} {
		if _, err := ParseSignals([]byte(line)); err == nil {
			t.Errorf("ParseSignals(%q) gave no error", line)
		}
	}
}

// The model server writes the members in the schema's order: a verdict in front of its reason would be decided without it.
func TestTheJudgeGivesItsReasonFirst(t *testing.T) {
	for _, text := range []string{SupportedSchema, AnswersSchema, ContextVerdictSchema} {
		if !strings.HasPrefix(text, `{"type":"object","properties":{"reason":`) {
			t.Errorf("the reason is not the first member of %s", text)
		}
	}
}
