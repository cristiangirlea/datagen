package qa

import (
	"encoding/json"
	"testing"

	"github.com/cristiangirlea/datagen/internal/schema"
)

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
		if record.Answerable && reply != record.Reply {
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
		{"supported", Supported, `{"supported":false}`, true},
		{"supported as text", Supported, `{"supported":"true"}`, false},
		{"supported with a reason", Supported, `{"supported":true,"why":"x"}`, false},
		{"answers", Answers, `{"answers":true}`, true},
		{"the other verdict's member", Answers, `{"supported":true}`, false},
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
