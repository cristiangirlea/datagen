// Package qa holds what the tool owns of a qa recipe: the schemas of the replies and the record written to data.jsonl.
package qa

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/cristiangirlea/datagen/internal/schema"
)

// The reply schemas are sent as the response format and checked again; a recipe cannot change them.
const (
	AnswerableSchema   = `{"type":"object","properties":{"question":{"type":"string","minLength":1},"answer":{"type":"string","minLength":1},"quote":{"type":"string","minLength":1}},"required":["question","answer","quote"],"additionalProperties":false}`
	UnanswerableSchema = `{"type":"object","properties":{"question":{"type":"string","minLength":1}},"required":["question"],"additionalProperties":false}`
	// The judge's verdicts: on an answerable record, and on one document of an unanswerable record.
	// The reason is first, so that the model has written it before it decides.
	SupportedSchema      = `{"type":"object","properties":{"reason":{"type":"string","minLength":1},"supported":{"type":"boolean"}},"required":["reason","supported"],"additionalProperties":false}`
	AnswersSchema        = `{"type":"object","properties":{"reason":{"type":"string","minLength":1},"answers":{"type":"boolean"}},"required":["reason","answers"],"additionalProperties":false}`
	ContextVerdictSchema = `{"type":"object","properties":{"reason":{"type":"string","minLength":1},"supported":{"type":"boolean"},"answers":{"type":"boolean"}},"required":["reason","supported","answers"],"additionalProperties":false}`
)

var (
	Answerable     = mustCompile(AnswerableSchema)
	Unanswerable   = mustCompile(UnanswerableSchema)
	Supported      = mustCompile(SupportedSchema)
	Answers        = mustCompile(AnswersSchema)
	ContextVerdict = mustCompile(ContextVerdictSchema)
)

func mustCompile(text string) *schema.Schema {
	compiled, err := schema.Compile([]byte(text))
	if err != nil {
		panic(err)
	}
	return compiled
}

// ConversationSchema is built once per reply shape when loading a multi-turn recipe.
type ConversationSchema struct {
	Raw      json.RawMessage
	Compiled *schema.Schema
}

func Conversation(turns int, answerable bool) ConversationSchema {
	final, required := `"question":{"type":"string","minLength":1}`, `"question"`
	if answerable {
		final += `,"answer":{"type":"string","minLength":1},"quote":{"type":"string","minLength":1}`
		required += `,"answer","quote"`
	}
	raw := fmt.Sprintf(`{"type":"object","properties":{"history":{"type":"array","minItems":%d,"maxItems":%d,"items":%s},%s},"required":["history",%s],"additionalProperties":false}`, turns-1, turns-1, AnswerableSchema, final, required)
	return ConversationSchema{Raw: json.RawMessage(raw), Compiled: mustCompile(raw)}
}

// Turn is a completed exchange grounded in the first sampled document.
type Turn struct {
	Question string `json:"question"`
	Answer   string `json:"answer"`
	Quote    string `json:"quote"`
}

const MaxTurns = 4

type History []Turn

// UnmarshalJSON bounds allocations even for dataset lines read without a schema.
func (h *History) UnmarshalJSON(data []byte) error {
	d := json.NewDecoder(bytes.NewReader(data))
	if token, err := d.Token(); err != nil || token != json.Delim('[') {
		return errors.New("expected a history array")
	}
	var turns History
	for d.More() {
		if len(turns) >= MaxTurns-1 {
			return errors.New("too many history exchanges")
		}
		var turn Turn
		if err := d.Decode(&turn); err != nil {
			return err
		}
		turns = append(turns, turn)
	}
	if _, err := d.Token(); err != nil {
		return err
	}
	*h = turns
	return nil
}

// Reply keeps the final turn at the top level, even when it has no answer.
type Reply struct {
	History  History `json:"history,omitempty"`
	Question string  `json:"question"`
	Answer   string  `json:"answer"`
	Quote    string  `json:"quote"`
}

// Query identifies the user's question in context. Quotes are evidence, not
// chat messages. The ordered JSON strings preserve turn boundaries.
func (r Reply) Query() string {
	if len(r.History) == 0 {
		return r.Question
	}
	messages := make([]string, 0, 2*len(r.History)+1)
	for _, turn := range r.History {
		messages = append(messages, turn.Question, turn.Answer)
	}
	data, _ := json.Marshal(append(messages, r.Question))
	return string(data)
}

// Ground checks every supplied quote. On generation it restores the exact
// source bytes. Later passes must already have those bytes.
func (r *Reply) Ground(document string, exact bool) bool {
	check := func(quote *string) bool {
		if exact {
			return *quote != "" && strings.Contains(document, *quote)
		}
		passage, ok := Passage(document, *quote)
		if ok {
			*quote = passage
		}
		return ok
	}
	for i := range r.History {
		if !check(&r.History[i].Quote) {
			return false
		}
	}
	return r.Quote == "" || check(&r.Quote)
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
	b.WriteByte('}')
	if len(r.Reply.History) > 0 {
		b.WriteString(`,"history":`)
		value(r.Reply.History)
	}
	b.WriteString(`,"question":`)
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

// ParseLine reads the index and reply, including history. The caller compares
// the line with the one its recipe writes for them.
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
