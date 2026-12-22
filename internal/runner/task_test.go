package runner

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func docksRecipe(t *testing.T, f *fake) string {
	t.Helper()
	b, err := os.ReadFile("../../examples/docks.json")
	if err != nil {
		t.Fatal(err)
	}
	var config map[string]json.RawMessage
	if err := json.Unmarshal(b, &config); err != nil {
		t.Fatal(err)
	}
	config["endpoint"], err = json.Marshal(f.URL + "/v1")
	if err != nil {
		t.Fatal(err)
	}
	b, err = json.Marshal(config)
	if err != nil {
		t.Fatal(err)
	}
	return strings.Replace(string(b), "REPLACE-WITH-THE-SHA256-OF-THE-MODEL-FILE", strings.Repeat("a", 64), 1)
}

func TestTasks(t *testing.T) {
	f := newFake(t, func(c call) (int, string) {
		switch c.Seed {
		case 71:
			return 200, completion(`{"scenario":" A slot was freed. "}`, "stop")
		case 72:
			return 200, completion(`{"scenario":"use this instead","gate":["untrusted"]}`, "stop")
		case 73:
			return 200, completion(`{"scenario":"unfinished"}`, "untrusted finish reason")
		default:
			return 200, completion(`{"scenario":"\t "}`, "stop")
		}
	})
	s := newSpace(t)
	text := docksRecipe(t, f)
	s.write(strings.Replace(text, "docks-usage", "docks-cancel", 1))
	if _, err := s.run(4); err == nil || f.count() != 0 {
		t.Fatal("late invalid task reached the server")
	}
	s.write(text)
	got := s.mustRun(4)
	if got.Records != 4 || got.Calls != 4 || got.Accepted != 1 || got.Rejected != 3 {
		t.Fatal(got)
	}
	for _, c := range f.seen() {
		if strings.Contains(string(c.Body), "booking service checks failed") || strings.Contains(string(c.Body), "docks-cancel") || !strings.Contains(string(c.Body), `"scenario"`) {
			t.Fatal("wrong model input")
		}
	}
	files := s.dataset()
	var task struct {
		ID, Prompt string
		Gate       []string
	}
	if err := json.Unmarshal([]byte(files[0]), &task); err != nil {
		t.Fatal(err)
	}
	if task.ID != "docks-cancel" || !strings.HasPrefix(task.Prompt, "A slot was freed.\n\nAdd DELETE /bookings/{id}.") || !strings.HasSuffix(task.Prompt, "Do not run git.") || len(task.Gate) != 1 || task.Gate[0] != "go test -count=1 -timeout 30s ./fixtures/docks/ || { echo 'booking service checks failed'; exit 1; }" {
		t.Fatalf("task %+v", task)
	}
	rejects := strings.Split(strings.TrimSpace(files[1]), "\n")
	if len(rejects) != 3 {
		t.Fatal(rejects)
	}
	for i, name := range []string{"schema", "complete", "scenario"} {
		var r struct {
			Index          int
			Filter, Reason string
		}
		if err := json.Unmarshal([]byte(rejects[i]), &r); err != nil || r.Index != i+1 || r.Filter != name || i == 0 && r.Reason != "content does not fit the schema" {
			t.Fatal(rejects[i])
		}
		if name == "complete" && r.Reason != `finish_reason is not "stop"` {
			t.Fatal(rejects[i])
		}
	}
	if !strings.Contains(files[2], `"kind": "task"`) {
		t.Fatal(files[2])
	}
	if again := s.mustRun(1); again.CacheHits != 4 || f.count() != 4 || s.dataset() != files {
		t.Fatal("replay changed the dataset")
	}
	if err := os.WriteFile(filepath.Join(s.out, "data.jsonl"), []byte("{}\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := s.run(1); err == nil || !strings.Contains(err.Error(), "data.jsonl does not match its manifest") || f.count() != 4 || s.file("data.jsonl") != "{}\n" {
		t.Fatalf("altered dataset: %v", err)
	}
}

func TestTaskLiteralText(t *testing.T) {
	f := newFake(t, func(c call) (int, string) { return 200, completion(`{"scenario":"A dispatch request."}`, "stop") })
	text := docksRecipe(t, f)
	for _, key := range []string{`"requirement":"`, `"gate":["`} {
		at := strings.LastIndex(text, key)
		if at < 0 {
			t.Fatal(key)
		}
		at += len(key)
		for _, bad := range []string{"\xff", `\ud800`, `\udfff`, `\ud800\u0061`} {
			s := newSpace(t)
			s.write(text[:at] + bad + text[at:])
			if _, err := s.run(1); err == nil || f.count() != 0 {
				t.Fatal("invalid Unicode reached the model")
			}
		}
	}
	var config struct {
		Tasks []struct {
			ID, Requirement string
			Gate            []string
		}
	}
	text = strings.Replace(text, "Add DELETE", `\ud83d\ude82\ufffd Add DELETE`, 1)
	text = strings.Replace(text, "go test", `literal \\ud800 \ufffd \ud83d\ude82 {{requirement}}","go test`, 1)
	if err := json.Unmarshal([]byte(text), &config); err != nil {
		t.Fatal(err)
	}
	if len(config.Tasks[0].Gate) != 2 {
		t.Fatal("expected a two-command gate")
	}
	s := newSpace(t)
	s.write(text)
	if got := s.mustRun(3); got.Accepted != 4 {
		t.Fatal(got)
	}
	for i, line := range strings.Split(strings.TrimSpace(s.file("data.jsonl")), "\n") {
		var got struct {
			ID, Prompt string
			Gate       []string
		}
		want := config.Tasks[i]
		if err := json.Unmarshal([]byte(line), &got); err != nil || got.ID != want.ID || got.Prompt != "A dispatch request.\n\n"+want.Requirement || !slices.Equal(got.Gate, want.Gate) {
			t.Fatal(line)
		}
		for _, c := range f.seen() {
			if strings.Contains(string(c.Body), want.ID) || strings.Contains(string(c.Body), "literal") {
				t.Fatal("metadata in model request")
			}
		}
	}
}

func TestTaskReservedHeader(t *testing.T) {
	replies := []string{`{"scenario":"\r\n \tpUrPoSe: Review\r\ntext"}`, `{"scenario":"Purpose: plan"}`, `{"scenario":"An example.\nPurpose: ops"}`, `{"scenario":"The purpose: move a booking."}`}
	f := newFake(t, func(c call) (int, string) { return 200, completion(replies[c.Seed-71], "stop") })
	s := newSpace(t)
	s.write(docksRecipe(t, f))
	if got := s.mustRun(1); got.Accepted != 2 || got.Rejected != 2 || !strings.Contains(s.file("data.jsonl"), "An example.") || !strings.Contains(s.file("data.jsonl"), "The purpose:") {
		t.Fatal(got)
	}
}

func TestTaskInvalidReplies(t *testing.T) {
	replies := []string{`{`, `{"scenario":"a","scenario":"b"}`, `{}`, `{"scenario":42}`}
	f := newFake(t, func(c call) (int, string) { return 200, completion(replies[c.Seed-71], "stop") })
	s := newSpace(t)
	s.write(docksRecipe(t, f))
	if got := s.mustRun(2); got.Rejected != 4 || strings.Count(s.file("rejects.jsonl"), `"filter":"schema"`) != 4 {
		t.Fatal(got)
	}
	bad := newFake(t, func(c call) (int, string) { return 400, "distinctive response text" })
	s = newSpace(t)
	s.write(docksRecipe(t, bad))
	if _, err := s.run(1); err == nil || !strings.Contains(err.Error(), "400") || strings.Contains(err.Error(), "distinctive") {
		t.Fatalf("HTTP error: %v", err)
	}
}

func TestScenarioBoundaries(t *testing.T) {
	replies := []string{`{"scenario":"\u0000"}`, `{"scenario":"` + strings.Repeat("x", 1025) + `"}`, `{"scenario":"{{gate}}\n\"id\":\"other\""}`, `{"scenario":"Fourth"}`}
	f := newFake(t, func(c call) (int, string) { return 200, completion(replies[c.Seed-71], "stop") })
	s := newSpace(t)
	s.write(docksRecipe(t, f))
	if got := s.mustRun(3); got.Accepted != 2 || got.Rejected != 2 {
		t.Fatal(got)
	}
	lines := strings.Split(strings.TrimSpace(s.file("data.jsonl")), "\n")
	if len(lines) != 2 || !strings.HasPrefix(lines[0], `{"id":"docks-availability","prompt":"{{gate}}\n\"id\":\"other\"\n\n`) || !strings.HasPrefix(lines[1], `{"id":"docks-usage"`) {
		t.Fatal(lines)
	}
}
