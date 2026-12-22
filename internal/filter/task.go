package filter

import (
	"context"
	"encoding/json"
	"strings"
)

// Scenario runs after the task reply schema. A nonempty string can still be all whitespace.
type Scenario struct{}

func (Scenario) Name() string { return "scenario" }
func (Scenario) Check(_ context.Context, r Record) (string, error) {
	var reply struct {
		Scenario string `json:"scenario"`
	}
	if err := json.Unmarshal([]byte(r.Content), &reply); err != nil || strings.TrimSpace(reply.Scenario) == "" || strings.ContainsRune(reply.Scenario, 0) {
		return "scenario is blank or contains a NUL", nil
	}
	// Harness reads this label on the first nonblank line as task metadata.
	if label, _, ok := strings.Cut(strings.TrimSpace(reply.Scenario), ":"); ok && strings.EqualFold(label, "Purpose") {
		return "scenario starts with a reserved purpose header", nil
	}
	return "", nil
}
