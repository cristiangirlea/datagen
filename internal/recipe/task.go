package recipe

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"unicode/utf16"
	"unicode/utf8"

	"github.com/cristiangirlea/datagen/internal/schema"
)

// validTaskText runs on the original bytes after JSON syntax validation. The JSON
// decoder silently replaces malformed UTF-8 and unpaired surrogate escapes with
// U+FFFD. In particular that would change a literal command. A real U+FFFD is fine.
func validTaskText(text []byte) bool {
	if !utf8.Valid(text) {
		return false
	}
	for {
		i := bytes.IndexByte(text, '\\')
		if i < 0 {
			return true
		}
		// All backslashes are in strings. Skip non-Unicode escapes in pairs.
		if text[i+1] != 'u' {
			text = text[i+2:]
			continue
		}
		n, _ := strconv.ParseUint(string(text[i+2:i+6]), 16, 16)
		text = text[i+6:]
		if utf16.IsSurrogate(rune(n)) {
			if len(text) < 6 || !bytes.HasPrefix(text, []byte(`\u`)) {
				return false
			}
			next, _ := strconv.ParseUint(string(text[2:6]), 16, 16)
			if utf16.DecodeRune(rune(n), rune(next)) == utf8.RuneError {
				return false
			}
			text = text[6:]
		}
	}
}

// Task is the recipe author's part of an eval task. Only the requirement goes to the model.
type Task struct {
	ID          string   `json:"id"`
	Requirement string   `json:"requirement"`
	Gate        []string `json:"gate"`
}

// ValidTaskID reports whether a decoded id is one a task may have: 1 to 64 letters, digits, '_' or '-', all ASCII.
func ValidTaskID(id string) bool {
	return namePattern.MatchString(id)
}

const scenarioSchema = `{"type":"object","properties":{"scenario":{"type":"string","minLength":1,"maxLength":1024}},"required":["scenario"],"additionalProperties":false}`

func (r *Recipe) validateTasks(members map[string]any) error {
	if len(r.Tasks) == 0 || len(r.Tasks) > MaxRecords {
		return fmt.Errorf("tasks must contain 1 to %d entries", MaxRecords)
	}
	for _, name := range []string{"inputs", "per_input", "schema", "corpus", "count", "turns", "categories", "unanswerable", "unanswerable_prompt", "judge", "bridge"} {
		if _, ok := members[name]; ok {
			return fmt.Errorf("%s is not a member of task recipes", name)
		}
	}
	if err := r.validSeed(); err != nil {
		return err
	}
	found := false
	for _, text := range []string{r.System, r.Prompt} {
		for _, match := range placeholder.FindAllStringSubmatch(text, -1) {
			if match[1] != "requirement" {
				return errors.New("only {{requirement}} is available in task templates")
			}
			found = true
		}
	}
	if !found || strings.TrimSpace(r.Prompt) == "" {
		return errors.New("task recipes need a prompt and a {{requirement}} placeholder")
	}
	seen := make(map[string]bool)
	for i, t := range r.Tasks {
		switch {
		case !ValidTaskID(t.ID):
			return fmt.Errorf("task %d: id must be 1 to 64 letters, digits, '_' or '-'", i)
		case seen[t.ID]:
			return fmt.Errorf("task %d: duplicate id", i)
		case strings.TrimSpace(t.Requirement) == "" || strings.ContainsRune(t.Requirement, 0):
			return fmt.Errorf("task %d: missing or invalid requirement", i)
		case len(t.Gate) == 0:
			return fmt.Errorf("task %d: missing gate", i)
		}
		seen[t.ID] = true
		for _, command := range t.Gate {
			if strings.TrimSpace(command) == "" || strings.ContainsRune(command, 0) {
				return fmt.Errorf("task %d: empty or invalid gate command", i)
			}
		}
	}
	r.Schema = json.RawMessage(scenarioSchema)
	var err error
	r.compiled, err = schema.Compile(r.Schema)
	return err
}

// Line attaches an accepted scenario to the unchanged requirement and literal commands.
// No model output is used as a template, an identifier or a command.
func (t Task) Line(content string) ([]byte, error) {
	var reply struct {
		Scenario string `json:"scenario"`
	}
	if err := json.Unmarshal([]byte(content), &reply); err != nil {
		return nil, errors.New("invalid task reply")
	}
	return json.Marshal(struct {
		ID     string   `json:"id"`
		Prompt string   `json:"prompt"`
		Gate   []string `json:"gate"`
	}{t.ID, strings.TrimSpace(reply.Scenario) + "\n\n" + t.Requirement, t.Gate})
}
