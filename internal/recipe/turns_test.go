package recipe

import (
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/schema"
)

func TestFollowupExample(t *testing.T) {
	raw, err := os.ReadFile("../../examples/followups.json")
	if err != nil {
		t.Fatal(err)
	}
	text := strings.ReplaceAll(string(raw), "REPLACE-WITH-THE-SHA256-OF-THE-MODEL-FILE", strings.Repeat("a", 64))
	const exchange = `{"question":"Q","answer":"A","quote":"C"}`
	for _, turns := range []int{2, 4} {
		r := qaRecipe(t, swap(t, text, `"turns": 2`, fmt.Sprintf(`"turns": %d`, turns)), 5)
		if r.Records() != 12 || r.Turns != turns {
			t.Fatal("unexpected recipe settings")
		}
		var unanswerable int
		for i := range r.Records() {
			answerable := r.Sample(i).Answerable
			if !answerable {
				unanswerable++
			}
			_, compiled := r.ReplySchema(i)
			for _, present := range []bool{false, true} {
				fields := `"question":"Follow-up?"`
				if present {
					fields += `,"answer":"A","quote":"C"`
				}
				for n := turns - 2; n <= turns; n++ {
					history := strings.TrimSuffix(strings.Repeat(exchange+",", n), ",")
					value, err := schema.Decode([]byte(`{"history":[` + history + `],` + fields + `}`))
					if err != nil {
						t.Fatal(err)
					}
					if (compiled.Validate(value) == nil) != (present == answerable && n == turns-1) {
						t.Fatalf("turns %d, record %d, history %d, answer %v", turns, i, n, present)
					}
				}
			}
		}
		if unanswerable != 3 {
			t.Fatalf("%d unanswerable", unanswerable)
		}
	}
}

func TestQATurns(t *testing.T) {
	with := func(text, turns string) string { return strings.Replace(text, "{", `{"turns":`+turns+",", 1) }
	for _, value := range []string{"0", "-1", "null", "1.5", "5", `"2"`} {
		if _, err := Parse([]byte(with(qaBase, value))); err == nil {
			t.Errorf("accepted turns %s", value)
		}
	}
	for _, text := range []string{base, taskBase} {
		if _, err := Parse([]byte(with(text, "1"))); err == nil {
			t.Errorf("accepted turns outside QA")
		}
	}
	old := qaRecipe(t, qaBase, 5)
	for turns := 1; turns <= 4; turns++ {
		r := qaRecipe(t, with(qaBase, fmt.Sprint(turns)), 5)
		for i := range r.Records() {
			sys, user := r.Prompts(i)
			oldSys, oldUser := old.Prompts(i)
			raw, _ := r.ReplySchema(i)
			prev, _ := old.ReplySchema(i)
			if turns == 1 {
				if sys != oldSys || user != oldUser || string(raw) != string(prev) {
					t.Fatalf("changed single turn %d", i)
				}
				continue
			}
			if sys != oldSys || !strings.HasPrefix(user, oldUser) || !strings.Contains(user, fmt.Sprintf("exactly %d earlier", turns-1)) || !strings.Contains(string(raw), fmt.Sprintf(`"minItems":%d,"maxItems":%d`, turns-1, turns-1)) {
				t.Fatalf("turns %d, record %d", turns, i)
			}
		}
	}
}
