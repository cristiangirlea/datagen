// Package filter decides which records are kept; every rejection carries its reason.
package filter

import (
	"context"
	"fmt"
	"strings"

	"github.com/cristiangirlea/datagen/internal/schema"
)

// Record is one model reply on its way to the dataset.
type Record struct {
	Index        int
	Content      string
	FinishReason string
}

// Filter accepts a record with an empty reason; an error means the check itself could not run.
type Filter interface {
	Name() string
	Check(ctx context.Context, r Record) (reason string, err error)
}

// Verdict names the filter that rejected the record, or nothing when it was accepted.
type Verdict struct {
	Filter string
	Reason string
}

// Accepted reports whether every filter let the record through.
func (v Verdict) Accepted() bool { return v.Filter == "" }

// Stat counts what one filter saw; a filter never sees a record an earlier one rejected.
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

// Complete rejects a reply that was cut off or is empty.
type Complete struct{}

func (Complete) Name() string { return "complete" }

func (Complete) Check(_ context.Context, r Record) (string, error) {
	if r.FinishReason != "stop" {
		return fmt.Sprintf("finish_reason is %q, not \"stop\"", r.FinishReason), nil
	}
	if strings.TrimSpace(r.Content) == "" {
		return "content is empty", nil
	}
	return "", nil
}

// Schema rejects content that is not one JSON value matching the recipe's schema.
type Schema struct {
	Spec *schema.Schema
}

func (Schema) Name() string { return "schema" }

func (f Schema) Check(_ context.Context, r Record) (string, error) {
	value, err := schema.Decode([]byte(r.Content))
	if err != nil {
		switch err.(type) {
		case *schema.DuplicateError, *schema.RangeError, *schema.DepthError:
			return err.Error(), nil
		}
		// Our own wording: the decoder's messages change between Go releases and would change rejects.jsonl.
		return "content is not a single JSON value", nil
	}
	if err := f.Spec.Validate(value); err != nil {
		return err.Error(), nil
	}
	return "", nil
}
