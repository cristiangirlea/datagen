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
)

// Grounded rejects an answerable qa record whose quote is not a passage of its document: there byte for byte, or reading the same once white space, dashes and quotation marks are spelled one way and Markdown marks are left out (qa.Passage). Its place is after the schema filter.
type Grounded struct {
	// Exact is for a dataset already written: a run stored the document's own bytes, so there the quote must be in the document byte for byte.
	Exact bool
}

func (Grounded) Name() string { return "grounded" }

// Applies: an unanswerable record quotes nothing.
func (Grounded) Applies(r Record) bool { return r.Document != nil }

func (g Grounded) Check(_ context.Context, r Record) (string, error) {
	reply, err := qa.ParseReply(r.Content)
	if err != nil {
		return "", err
	}
	found := strings.Contains(r.Document.Text, reply.Quote)
	if !g.Exact {
		_, found = qa.Passage(r.Document.Text, reply.Quote)
	}
	if !found {
		return notQuotedIn(r.Document.ID), nil
	}
	return "", nil
}

// notQuotedIn has the id and not the quote: a reason is shown where a document's text must not be.
func notQuotedIn(id string) string {
	return fmt.Sprintf("the quote is not in document %q", id)
}

// Duplicate rejects a qa record whose question an earlier accepted record already asks, byte for byte. Its place is last: what passes it is accepted.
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
	question := sha256.Sum256([]byte(reply.Question))
	if first, seen := d.first[question]; seen {
		return askedBy + strconv.Itoa(first), nil
	}
	d.first[question] = r.Index
	return "", nil
}

// askedBy is followed by the index of the earlier record.
const askedBy = "the question is that of record "

// CanGive reports whether the named filter of a qa run gives this reason for a record: one of its fixed phrases, the form with the id of the document the record was written from, or the one with the index of an earlier record.
// document is nil for an unanswerable record; accepted reports whether a record of that index was accepted before this one.
func CanGive(name, reason string, document *corpus.Document, accepted func(index int) bool) bool {
	switch name {
	case "complete":
		return reason == reasonCutOff || reason == reasonEmpty
	case "schema":
		return slices.Contains([]string{reasonTwice, reasonRange, reasonNotJSON, reasonNoFit, (&schema.DepthError{}).Error()}, reason)
	case "grounded":
		return document != nil && reason == notQuotedIn(document.ID)
	case "duplicate":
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
		supported, problem := verdict(reply, "supported")
		switch {
		case problem != "":
			return fmt.Sprintf("the judge's reply about document %q does not count: %s", reply.DocumentID, problem), nil
		case !supported:
			return fmt.Sprintf("the judge does not find the answer supported by document %q", reply.DocumentID), nil
		}
		return "", nil
	}
	if len(r.Judged) == 0 {
		return "", errors.New("an unanswerable record has a judge reply for each of its documents")
	}
	unusable := ""
	for _, reply := range r.Judged {
		answers, problem := verdict(reply, "answers")
		// The first document that answers decides, also after a reply that does not count.
		if problem == "" && answers {
			return fmt.Sprintf("document %q answers the question", reply.DocumentID), nil
		}
		if problem != "" && unusable == "" {
			unusable = fmt.Sprintf("the judge's reply about document %q does not count: %s", reply.DocumentID, problem)
		}
	}
	return unusable, nil
}

// verdict reads the one boolean of a judge reply, or says why the reply does not count.
func verdict(reply JudgeReply, member string) (value bool, problem string) {
	// Quiet: a judge's reply is written from a document too.
	if problem, _ := (Complete{Quiet: true}).Check(context.Background(), Record{Content: reply.Content, FinishReason: reply.FinishReason}); problem != "" {
		return false, problem
	}
	spec := qa.Supported
	if member == "answers" {
		spec = qa.Answers
	}
	if problem := matches(spec, reply.Content, true); problem != "" {
		return false, problem
	}
	// The schema left one member, a boolean.
	var found map[string]bool
	if err := json.Unmarshal([]byte(reply.Content), &found); err != nil {
		return false, "content is not a single JSON value"
	}
	return found[member], ""
}
