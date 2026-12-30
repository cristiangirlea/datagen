// Package filter decides which records are kept; every rejection carries its reason.
package filter

import (
	"context"
	"fmt"
	"strings"

	"github.com/cristiangirlea/datagen/internal/corpus"
	"github.com/cristiangirlea/datagen/internal/schema"
)

// Record is one model reply on its way to the dataset.
type Record struct {
	Index        int
	Content      string
	FinishReason string
	// Document is what an answerable qa record was written from; nil for every other record.
	Document *corpus.Document
	// HistoryDocument supports all earlier turns, even for an unanswerable final question.
	HistoryDocument *corpus.Document
	// Judged is the judge's replies about the record, one for each document it was asked about; only the judge filter reads it.
	Judged []JudgeReply
}

// Filter accepts a record with an empty reason; an error means the check itself could not run.
type Filter interface {
	Name() string
	Check(ctx context.Context, r Record) (reason string, err error)
}

// Scoped is a filter that is only about some records; the others pass it without being counted.
type Scoped interface {
	Applies(r Record) bool
}

// Verdict names the filter that rejected the record, or nothing when it was accepted.
type Verdict struct {
	Filter string
	Reason string
}

// Accepted reports whether every filter let the record through.
func (v Verdict) Accepted() bool { return v.Filter == "" }

// Stat counts what one filter checked; a filter never sees a record an earlier one rejected.
type Stat struct {
	Name     string
	Checked  int
	Rejected int
}

// Chain is used from one goroutine, in record order, so counts and reasons are reproducible.
type Chain struct {
	filters []Filter
	stats   []Stat
}

// NewChain applies the filters in the order given.
func NewChain(filters ...Filter) *Chain {
	c := &Chain{filters: filters, stats: make([]Stat, len(filters))}
	for i, f := range filters {
		c.stats[i].Name = f.Name()
	}
	return c
}

// Apply stops at the first rejection.
func (c *Chain) Apply(ctx context.Context, r Record) (Verdict, error) {
	for i, f := range c.filters {
		if scoped, ok := f.(Scoped); ok && !scoped.Applies(r) {
			continue
		}
		reason, err := f.Check(ctx, r)
		if err != nil {
			return Verdict{}, fmt.Errorf("filter %s: %w", f.Name(), err)
		}
		c.stats[i].Checked++
		if reason != "" {
			c.stats[i].Rejected++
			return Verdict{Filter: f.Name(), Reason: reason}, nil
		}
	}
	return Verdict{}, nil
}

// Stats returns one entry per filter, in chain order.
func (c *Chain) Stats() []Stat {
	return append([]Stat(nil), c.stats...)
}

// The reasons in fixed words: all a quiet filter says, so a reason can be told from any other text.
const (
	reasonCutOff     = `finish_reason is not "stop"`
	reasonEmpty      = "content is empty"
	reasonUnfinished = "an answer stops before the content it announces"
	reasonTwice      = "content has a member twice"
	reasonRange      = "content has a number out of range"
	reasonNotJSON    = "content is not a single JSON value"
	reasonNoFit      = "content does not fit the schema"
)

// Complete rejects a reply that was cut off or is empty, and one written from a document with an unfinished answer.
type Complete struct {
	// Quiet keeps the reply's own words out of the reason: set for a reply that was written from a document.
	Quiet bool
}

func (Complete) Name() string { return "complete" }

func (f Complete) Check(_ context.Context, r Record) (string, error) {
	if r.FinishReason != "stop" {
		if f.Quiet {
			return reasonCutOff, nil
		}
		return fmt.Sprintf("finish_reason is %q, not \"stop\"", r.FinishReason), nil
	}
	if strings.TrimSpace(r.Content) == "" {
		return reasonEmpty, nil
	}
	if hasUnfinishedAnswer(r) {
		return reasonUnfinished, nil
	}
	return "", nil
}

// Schema rejects content that is not one JSON value matching the recipe's schema.
type Schema struct {
	Spec *schema.Schema
	// For gives each record its schema where the records do not share one; nil means Spec.
	For func(index int) *schema.Schema
	// Quiet is as for Complete: the reason has no member name, value or path of the reply.
	Quiet bool
}

func (Schema) Name() string { return "schema" }

func (f Schema) Check(_ context.Context, r Record) (string, error) {
	return matches(f.spec(r.Index), r.Content, f.Quiet), nil
}

func (f Schema) spec(index int) *schema.Schema {
	if f.For != nil {
		return f.For(index)
	}
	return f.Spec
}

// matches returns why the content is not one JSON value that fits the schema, or nothing. A quiet reason is one of a fixed set.
func matches(spec *schema.Schema, content string, quiet bool) string {
	value, err := schema.Decode([]byte(content))
	if err != nil {
		switch err.(type) {
		case *schema.DuplicateError:
			if quiet {
				return reasonTwice
			}
			return err.Error()
		case *schema.RangeError:
			if quiet {
				return reasonRange
			}
			return err.Error()
		case *schema.DepthError:
			return err.Error()
		}
		// Our own wording: the decoder's messages change between Go releases and would change rejects.jsonl.
		return reasonNotJSON
	}
	if err := spec.Validate(value); err != nil {
		if quiet {
			return reasonNoFit
		}
		return err.Error()
	}
	return ""
}
