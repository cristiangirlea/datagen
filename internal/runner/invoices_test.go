package runner

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func TestInvoiceRecipe(t *testing.T) {
	b, err := os.ReadFile("../../examples/invoices.json")
	if err != nil {
		t.Fatal(err)
	}
	const line = `{"description":"Packing tape","quantity":3,"unit_price":"0.50"}`
	const ro = `{"market":"RO-RON","lines":[` + line + `,` + line + `]}`
	const gb = `{"market":"GB-GBP","lines":[` + line + `,` + line + `,` + line + `,` + line + `]}`
	replies := []string{
		ro,
		strings.Replace(ro, "RO-RON", "RO-GBP", 1),
		gb,
		strings.Replace(gb, `"0.50"`, "0.5", 1),
		strings.Replace(ro, `"quantity":3`, `"quantity":0`, 1),
		strings.Replace(ro, `"quantity":3`, `"quantity":1.5`, 1),
		strings.Replace(gb, `"quantity":3`, `"quantity":51`, 1),
		strings.Replace(gb, "Packing tape", "Other", 1),
		strings.Replace(ro, ","+line, "", 1),
		strings.Replace(ro, line, `{"description":"Packing tape","quantity":1}`, 1),
		strings.Replace(gb, line, line+","+line, 1),
		strings.Replace(gb, `"lines":`, `"total":1,"lines":`, 1),
	}
	f := newFake(t, func(c call) (int, string) {
		i := c.Seed - 3100
		if i < 0 || i >= int64(len(replies)) {
			t.Errorf("unexpected seed %d", c.Seed)
			return 400, ""
		}
		return 200, completion(replies[i], "stop")
	})
	recipe := strings.Replace(string(b), "http://localhost:8081/v1", f.URL+"/v1", 1)
	if !strings.Contains(recipe, f.URL) {
		t.Fatal("example endpoint changed")
	}
	s := newSpace(t)
	s.write(strings.Replace(recipe, "REPLACE-WITH-THE-SHA256-OF-THE-MODEL-FILE", strings.Repeat("a", 64), 1))
	if got := s.mustRun(4); got.Accepted != 2 || got.Rejected != 10 || got.Calls != 12 {
		t.Fatal(got)
	}
	// Verify what the recipe requested independently of the seed-based replies.
	requests := make(map[string]int)
	for _, c := range f.seen() {
		var body struct {
			Messages []struct{ Role, Content string }
		}
		if err := json.Unmarshal(c.Body, &body); err != nil {
			t.Fatal(err)
		}
		for _, message := range body.Messages {
			if message.Role == "user" {
				requests[message.Content]++
			}
		}
	}
	for _, market := range []string{"RO-RON", "GB-GBP"} {
		for _, order := range []string{"packing supplies", "filing supplies", "a mix of packing and filing supplies"} {
			count := 0
			for prompt, n := range requests {
				if strings.Contains(prompt, market) && strings.Contains(prompt, "ordered "+order+" for") {
					count += n
				}
			}
			if count != 2 {
				t.Fatalf("got %d requests for %s %s, want 2", count, market, order)
			}
		}
	}
	files := s.dataset()
	lines := strings.Split(strings.TrimSpace(files[0]), "\n")
	if len(lines) != 2 || strings.Count(files[1], `"filter":"schema"`) != 10 {
		t.Fatal(files[0], files[1])
	}
	for i, want := range []string{"RO-RON", "GB-GBP"} {
		var got struct {
			Market string
			Lines  []struct {
				Price string `json:"unit_price"`
			}
		}
		if err := json.Unmarshal([]byte(lines[i]), &got); err != nil || got.Market != want || len(got.Lines) != 2+2*i || got.Lines[0].Price != "0.50" {
			t.Fatal(lines[i])
		}
	}
	if got := s.mustRun(1); got.CacheHits != 12 || f.count() != 12 || files != s.dataset() {
		t.Fatal("invoice replay changed the dataset")
	}
}
