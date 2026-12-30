package filter

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/cristiangirlea/datagen/internal/corpus"
	"github.com/cristiangirlea/datagen/internal/qa"
	"github.com/cristiangirlea/datagen/internal/schema"
	"github.com/cristiangirlea/datagen/internal/sections"
)

// hasUnfinishedAnswer looks at every answer the record is to have. Content that is not a reply is left to the schema filter.
func hasUnfinishedAnswer(r Record) bool {
	if r.Document == nil && r.HistoryDocument == nil {
		return false
	}
	reply, err := qa.ParseReply(r.Content)
	if err != nil {
		return false
	}
	return (r.Document != nil && unfinished(reply.Answer)) || slices.ContainsFunc(reply.History, func(t qa.Turn) bool { return unfinished(t.Answer) })
}

// unfinished reports whether the answer ends with a colon or leaves a code block open.
func unfinished(answer string) bool {
	return strings.HasSuffix(strings.TrimSpace(answer), ":") || sections.EndsInFence(answer)
}

// Grounded checks every quote against the first sampled document after schema validation.
type Grounded struct {
	// Exact is for a dataset already written: a run stored the document's own bytes, so there the quote must be in the document byte for byte.
	Exact bool
}

func (Grounded) Name() string { return "grounded" }

func (Grounded) Applies(r Record) bool { return r.Document != nil || r.HistoryDocument != nil }

func (g Grounded) Check(_ context.Context, r Record) (string, error) {
	reply, err := qa.ParseReply(r.Content)
	if err != nil {
		return "", err
	}
	source := r.Document
	if source == nil {
		source = r.HistoryDocument
	}
	if (r.Document != nil && reply.Quote == "") || !reply.Ground(source.Text, g.Exact) {
		return notQuotedIn(source.ID), nil
	}
	return "", nil
}

// notQuotedIn has the id and not the quote: a reason is shown where a document's text must not be.
func notQuotedIn(id string) string {
	return fmt.Sprintf("the quote is not in document %q", id)
}

// Duplicate rejects repeated questions within one conversation, or a final
// question already asked in the same context by an earlier accepted record.
type Duplicate struct {
	// The hash of each accepted question with the index of its record: the memory does not grow with the questions' length.
	first map[[sha256.Size]byte]int
}

// NewDuplicate starts with no question seen.
func NewDuplicate() *Duplicate {
	return &Duplicate{first: map[[sha256.Size]byte]int{}}
}

func (*Duplicate) Name() string { return "duplicate" }

func (d *Duplicate) Check(_ context.Context, r Record) (string, error) {
	reply, err := qa.ParseReply(r.Content)
	if err != nil {
		return "", err
	}
	for i, turn := range reply.History {
		if turn.Question == reply.Question || slices.ContainsFunc(reply.History[:i], func(t qa.Turn) bool { return t.Question == turn.Question }) {
			return repeatedQuestion, nil
		}
	}
	question := sha256.Sum256([]byte(reply.Query()))
	if first, seen := d.first[question]; seen {
		return askedBy + strconv.Itoa(first), nil
	}
	d.first[question] = r.Index
	return "", nil
}

// askedBy is followed by the index of the earlier record.
const askedBy = "the question is that of record "
const repeatedQuestion = "the conversation repeats a question"

// CanGive reports whether the named filter of a qa run gives this reason for a record: one of its fixed phrases, the form with the id of the document the record was written from, or the one with the index of an earlier record.
// document is nil when no quote is expected. accepted reports whether a record of that index was accepted before this one.
func CanGive(name, reason string, document *corpus.Document, hasHistory bool, accepted func(index int) bool) bool {
	switch name {
	case "complete":
		return reason == reasonCutOff || reason == reasonEmpty || (reason == reasonUnfinished && document != nil)
	case "schema":
		return slices.Contains([]string{reasonTwice, reasonRange, reasonNotJSON, reasonNoFit, (&schema.DepthError{}).Error()}, reason)
	case "grounded":
		return document != nil && reason == notQuotedIn(document.ID)
	case "duplicate":
		if reason == repeatedQuestion {
			return hasHistory
		}
		digits, ok := strings.CutPrefix(reason, askedBy)
		index, err := strconv.Atoi(digits)
		// Spelled as the filter spells it: no sign, no zero in front.
		return ok && err == nil && strconv.Itoa(index) == digits && accepted(index)
	}
	return false
}

// JudgeReply is what the judge said about a record and one document.
type JudgeReply struct {
	DocumentID   string
	Content      string
	FinishReason string
}

// Judge rejects a qa record the judge did not agree with. A reply that is cut off or does not fit its schema is never agreement.
type Judge struct{}

func (Judge) Name() string { return "judge" }

func (Judge) Check(_ context.Context, r Record) (string, error) {
	if r.Document != nil {
		if len(r.Judged) != 1 {
			return "", errors.New("an answerable record has one judge reply")
		}
		reply := r.Judged[0]
		said, problem := verdict(reply, qa.Supported)
		switch {
		case problem != "":
			return fmt.Sprintf("the judge's reply about document %q does not count: %s", reply.DocumentID, problem), nil
		case !said.Supported && r.HistoryDocument != nil:
			return conversationRejected, nil
		case !said.Supported:
			return fmt.Sprintf("the judge does not find the answer supported by document %q", reply.DocumentID), nil
		}
		return "", nil
	}
	if len(r.Judged) == 0 {
		return "", errors.New("an unanswerable record has a judge reply for each of its documents")
	}
	unusable := ""
	spec := qa.Answers
	if r.HistoryDocument != nil {
		spec = qa.ContextVerdict
	}
	for _, reply := range r.Judged {
		said, problem := verdict(reply, spec)
		if problem == "" && r.HistoryDocument != nil && !said.Supported {
			return conversationRejected, nil
		}
		// The first document that answers decides, also after a reply that does not count.
		if problem == "" && said.Answers {
			if r.HistoryDocument != nil {
				return fmt.Sprintf("the judge finds an answer in the history or document %q", reply.DocumentID), nil
			}
			return fmt.Sprintf("document %q answers the question", reply.DocumentID), nil
		}
		if problem != "" && unusable == "" {
			unusable = fmt.Sprintf("the judge's reply about document %q does not count: %s", reply.DocumentID, problem)
		}
	}
	return unusable, nil
}

const conversationRejected = "the judge did not confirm both conversational coherence and support for every answer"

// decision is what a judge reply decides. Its reason stays in the reply: it can repeat the document.
type decision struct {
	Reason    string `json:"reason"`
	Supported bool   `json:"supported"`
	Answers   bool   `json:"answers"`
}

// reasonFirst reports whether the first member of the object is its reason: a schema does not order members, and a reason after the verdict only defends it.
func reasonFirst(content string) bool {
	dec := json.NewDecoder(strings.NewReader(content))
	if _, err := dec.Token(); err != nil {
		return false
	}
	name, err := dec.Token()
	return err == nil && name == "reason"
}

// verdict reads the decision of a judge reply, or says why the reply does not count.
func verdict(reply JudgeReply, spec *schema.Schema) (decision, string) {
	// Quiet: a judge's reply is written from a document too.
	if problem, _ := (Complete{Quiet: true}).Check(context.Background(), Record{Content: reply.Content, FinishReason: reply.FinishReason}); problem != "" {
		return decision{}, problem
	}
	if problem := matches(spec, reply.Content, true); problem != "" {
		return decision{}, problem
	}
	var found decision
	if err := json.Unmarshal([]byte(reply.Content), &found); err != nil {
		return decision{}, "content is not a single JSON value"
	}
	if strings.TrimSpace(found.Reason) == "" {
		return decision{}, "its reason is blank"
	}
	if !reasonFirst(reply.Content) {
		return decision{}, "it gives a verdict before its reason"
	}
	return found, ""
}
