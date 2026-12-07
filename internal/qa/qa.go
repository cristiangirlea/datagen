// Package qa holds what the tool owns of a qa recipe: the schemas of the replies and the record written to data.jsonl.
package qa

import (
	"bytes"
	"encoding/json"
	"errors"

	"github.com/cristiangirlea/datagen/internal/schema"
)

// The reply schemas are sent as the response format and checked again; a recipe cannot change them.
const (
	AnswerableSchema   = `{"type":"object","properties":{"question":{"type":"string","minLength":1},"answer":{"type":"string","minLength":1},"quote":{"type":"string","minLength":1}},"required":["question","answer","quote"],"additionalProperties":false}`
	UnanswerableSchema = `{"type":"object","properties":{"question":{"type":"string","minLength":1}},"required":["question"],"additionalProperties":false}`
	// The judge's verdicts: on an answerable record, and on one document of an unanswerable record.
	SupportedSchema = `{"type":"object","properties":{"supported":{"type":"boolean"}},"required":["supported"],"additionalProperties":false}`
	AnswersSchema   = `{"type":"object","properties":{"answers":{"type":"boolean"}},"required":["answers"],"additionalProperties":false}`
)

var (
	Answerable   = mustCompile(AnswerableSchema)
	Unanswerable = mustCompile(UnanswerableSchema)
	Supported    = mustCompile(SupportedSchema)
	Answers      = mustCompile(AnswersSchema)
)

func mustCompile(text string) *schema.Schema {
	compiled, err := schema.Compile([]byte(text))
	if err != nil {
		panic(err)
	}
	return compiled
}

// Reply is the model's reply to a qa prompt; an unanswerable one has only the question.
type Reply struct {
	Question string `json:"question"`
	Answer   string `json:"answer"`
	Quote    string `json:"quote"`
}

// ParseReply reads a reply that already passed its schema.
func ParseReply(content string) (Reply, error) {
	var r Reply
	if err := json.Unmarshal([]byte(content), &r); err != nil || r.Question == "" {
		return Reply{}, errors.New("the reply is not a qa reply: the schema filter comes first")
	}
	return r, nil
}

// Choice is the value sampled for one category.
type Choice struct {
	Name  string
	Value string
}

// Nearest is the earlier accepted question that a record's question is most like.
type Nearest struct {
	// Index is that record's index.
	Index int
	// Similarity is the dot product of the two unit vectors the bridge returned: their cosine.
	Similarity float64
}

// Signals are the numbers the bridge gave a record; they are recorded and nothing is rejected on them.
// A recipe without a bridge member has none, and its lines have no member for them.
type Signals struct {
	// Rerank is the score of the answer against its document: answerable records only.
	Rerank *float64
	// Nearest is there from the second accepted record on.
	Nearest *Nearest
}

// Record is one line of a qa dataset's data.jsonl. The document ids are the ones the tool sampled, never the model's.
type Record struct {
	Index       int
	Answerable  bool
	DocumentIDs []string
	Categories  []Choice
	Reply       Reply
	Signals     Signals
}

// Line is the record as JSON on one line, without the newline: the same record always gives the same bytes.
func (r Record) Line() []byte {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	value := func(v any) {
		enc.Encode(v)
		// The encoder ends every value with a newline.
		b.Truncate(b.Len() - 1)
	}
	b.WriteString(`{"index":`)
	value(r.Index)
	b.WriteString(`,"answerable":`)
	value(r.Answerable)
	b.WriteString(`,"document_id":`)
	if r.Answerable {
		value(r.DocumentIDs[0])
	} else {
		b.WriteString("null")
	}
	b.WriteString(`,"document_ids":`)
	value(r.DocumentIDs)
	// Written by hand: an object keeps the recipe's order of the categories, a map would sort them.
	b.WriteString(`,"categories":{`)
	for i, choice := range r.Categories {
		if i > 0 {
			b.WriteByte(',')
		}
		value(choice.Name)
		b.WriteByte(':')
		value(choice.Value)
	}
	b.WriteString(`},"question":`)
	value(r.Reply.Question)
	if r.Answerable {
		b.WriteString(`,"answer":`)
		value(r.Reply.Answer)
		b.WriteString(`,"quote":`)
		value(r.Reply.Quote)
	}
	if r.Signals.Rerank != nil {
		b.WriteString(`,"rerank_score":`)
		value(*r.Signals.Rerank)
	}
	if n := r.Signals.Nearest; n != nil {
		b.WriteString(`,"nearest_similarity":`)
		value(n.Similarity)
		b.WriteString(`,"nearest_index":`)
		value(n.Index)
	}
	b.WriteByte('}')
	return b.Bytes()
}

// ParseLine reads back what the judge needs of a line: the index and the reply. The caller compares the line with the one its recipe writes for them.
func ParseLine(line []byte) (index int, reply Reply, err error) {
	var found struct {
		Index *int `json:"index"`
		Reply
	}
	if err := json.Unmarshal(line, &found); err != nil || found.Index == nil {
		return 0, Reply{}, errors.New("not a qa record")
	}
	return *found.Index, found.Reply, nil
}

// ParseSignals reads the members of a line that the bridge's numbers are written in. The caller compares the line with the one it writes for them, which also holds the numbers to the form the tool writes.
func ParseSignals(line []byte) (Signals, error) {
	var found struct {
		Rerank     *float64 `json:"rerank_score"`
		Similarity *float64 `json:"nearest_similarity"`
		Index      *int     `json:"nearest_index"`
	}
	if err := json.Unmarshal(line, &found); err != nil {
		return Signals{}, errors.New("not a qa record")
	}
	s := Signals{Rerank: found.Rerank}
	switch {
	case found.Similarity != nil && found.Index != nil:
		s.Nearest = &Nearest{Index: *found.Index, Similarity: *found.Similarity}
	case found.Similarity != nil || found.Index != nil:
		return Signals{}, errors.New("a nearest question needs both its index and its similarity")
	}
	return s, nil
}
