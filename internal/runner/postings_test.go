package runner

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/recipe"
	"github.com/cristiangirlea/datagen/internal/schema"
)

func TestPostingRecipe(t *testing.T) {
	b, err := os.ReadFile("../../examples/postings.json")
	if err != nil {
		t.Fatal(err)
	}
	type posting struct {
		title, city, employer string
	}
	roles := []posting{
		{"Welder", "Northbridge", "Example Fabrication Ltd"},
		{"Pastry Chef", "Eastmere", "Example Bakery Ltd"},
		{"Payroll Clerk", "Westhaven", "Example Accounts Ltd"},
	}
	const sample = `{"title":"Welder","city":"Northbridge","employer":"Example Fabrication Ltd","contract":"full-time","salary_min":20000,"salary_max":30000,"skills":["planning","training","scheduling"],"description":"Handle planning and scheduling. Provide training for the team."}`
	invalid := []string{
		strings.Replace(sample, "Example Fabrication Ltd", "Unlisted Ltd", 1),
		strings.Replace(sample, `,"scheduling"`, "", 1),
		strings.Replace(sample, "Handle planning and scheduling.", strings.Repeat("x", 451), 1),
	}
	f := newFake(t, func(c call) (int, string) {
		i := c.Seed - 42
		if i < 0 || i >= int64(2*len(roles)) {
			t.Errorf("unexpected seed %d", c.Seed)
			return 400, ""
		}
		role := roles[i/2]
		var body struct {
			Messages []struct{ Role, Content string }
		}
		if err := json.Unmarshal(c.Body, &body); err != nil {
			t.Error(err)
			return 400, ""
		}
		var system, prompt string
		for _, m := range body.Messages {
			switch m.Role {
			case "system":
				system = m.Content
			case "user":
				prompt = m.Content
			}
		}
		if !strings.Contains(system, "Omit contact details") || !strings.Contains(prompt, "two short sentences") || !strings.Contains(prompt, "all three skill phrases") {
			t.Errorf("seed %d missing posting constraints", c.Seed)
		}
		for _, want := range []string{role.title, role.city, role.employer} {
			if !strings.Contains(prompt, want) {
				t.Errorf("seed %d missing %q in prompt", c.Seed, want)
			}
		}
		reply := sample
		if i%2 != 0 {
			reply = invalid[i/2]
		}
		reply = strings.NewReplacer("Welder", role.title, "Northbridge", role.city, "Example Fabrication Ltd", role.employer).Replace(reply)
		return 200, completion(reply, "stop")
	})
	const endpoint = "http://localhost:8081/v1"
	if !strings.Contains(string(b), endpoint) {
		t.Fatal("example endpoint changed")
	}
	s := newSpace(t)
	s.write(strings.NewReplacer(endpoint, f.URL+"/v1", "REPLACE-WITH-THE-SHA256-OF-THE-MODEL-FILE", strings.Repeat("a", 64)).Replace(string(b)))
	r, err := recipe.Load(s.recipe)
	if err != nil {
		t.Fatal(err)
	}
	for _, change := range []struct{ from, to string }{
		{"Welder", "Painter"},
		{"Northbridge", "Other town"},
		{`"scheduling"`, `"scheduling","design"`},
		{"20000", "0"},
		{"30000", "0"},
	} {
		value, err := schema.Decode([]byte(strings.Replace(sample, change.from, change.to, 1)))
		if err != nil {
			t.Fatal(err)
		}
		if r.CompiledSchema().Validate(value) == nil {
			t.Errorf("accepted %q in place of %q", change.to, change.from)
		}
	}
	if got := s.mustRun(3); got.Calls != 6 || got.Accepted != 3 || got.Rejected != 3 {
		t.Fatal(got)
	}
	files := s.dataset()
	lines := strings.Split(strings.TrimSpace(files[0]), "\n")
	if len(lines) != len(roles) || strings.Count(files[1], `"filter":"schema"`) != 3 {
		t.Fatal(files)
	}
	for i, line := range lines {
		var got struct{ Title, City, Employer string }
		if err := json.Unmarshal([]byte(line), &got); err != nil || (posting{got.Title, got.City, got.Employer}) != roles[i] {
			t.Fatalf("posting %d: %s", i, line)
		}
	}
	if got := s.mustRun(1); got.CacheHits != 6 || f.count() != 6 || files != s.dataset() {
		t.Fatal("posting replay changed the dataset")
	}
}
