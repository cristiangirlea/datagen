package recipe

import (
	"strings"
	"testing"
)

const taskBase = `{"kind":"task","name":"orders","endpoint":"https://model.example/v1","model":{"id":"m","file_sha256":"00000000000000000000000000000000000000000000000000000000000000ab"},"sampling":{"max_tokens":40},"seed":3,"prompt":"Describe {{requirement}}","tasks":[{"id":"one","requirement":"First {{gate}}","gate":["check one"]},{"id":"two","requirement":"Second","gate":["check two"]}]}`

func TestTaskRecipe(t *testing.T) {
	r, err := Parse([]byte(taskBase))
	if err != nil {
		t.Fatal(err)
	}
	if r.Records() != 2 || r.SeedFor(1) != 4 {
		t.Fatal("expected one record per task")
	}
	if _, p := r.Prompts(0); p != "Describe First {{gate}}" {
		t.Fatalf("prompt %q", p)
	}
	for _, c := range []struct{ old, new, want string }{
		{`"id":"two"`, `"id":"one"`, "duplicate id"},
		{`"id":"two"`, `"id":"a.b"`, "id must"},
		{`"id":"two",`, "", "id must"},
		{`,"gate":["check two"]`, "", "missing gate"},
		{`["check two"]`, `[""]`, "invalid gate"},
		{`["check two"]`, `["  "]`, "invalid gate"},
		{`"id":"two"`, `"ID":"two"`, "unknown field"},
		{`"Second"`, `"  "`, "requirement"},
		{`"Second"`, `"a\u0000b"`, "requirement"},
		{`["check two"]`, `[]`, "missing gate"},
		{`["check two"]`, `["a",null]`, "invalid gate"},
		{`["check two"]`, `["a\u0000"]`, "invalid gate"},
		{`"seed":3`, `"seed":2147483647`, "seed must"},
		{"{{requirement}}", "{{gate}}", "only {{requirement}}"},
		{"{{requirement}}", "generic", "placeholder"},
		{`"seed":3`, `"inputs":null`, "inputs is not"},
		{`"seed":3`, `"schema":null`, "schema is not"},
		{`"seed":3`, `"bridge":null`, "bridge is not"},
	} {
		_, err := Parse([]byte(swap(t, taskBase, c.old, c.new)))
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want %s", c.new, err, c.want)
		}
	}
	for _, text := range []string{base, qaBase} {
		_, err := Parse([]byte(strings.Replace(text, "{", `{"tasks":null,`, 1)))
		if err == nil || !strings.Contains(err.Error(), "tasks is a member") {
			t.Errorf("other recipe accepted tasks or wrong error: %v", err)
		}
	}
}
