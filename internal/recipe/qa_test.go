package recipe

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/corpus"
	"github.com/cristiangirlea/datagen/internal/qa"
)

const qaBase = `{
  "kind": "qa",
  "name": "handbook",
  "endpoint": "http://127.0.0.1:8081/v1",
  "model": {"id": "generator", "file_sha256": "00000000000000000000000000000000000000000000000000000000000000AB", "family": "family-a"},
  "sampling": {"temperature": 0.8, "max_tokens": 256},
  "seed": 42,
  "corpus": "docs/corpus.jsonl",
  "count": 20,
  "categories": [
    {"name": "type", "values": [{"value": "factual", "weight": 3}, {"value": "how-to", "weight": 1}]},
    {"name": "persona", "values": [{"value": "a novice", "weight": 1}, {"value": "an expert", "weight": 1}]}
  ],
  "unanswerable": {"share": 0.25, "documents": 2},
  "system": "You write {{type}} questions.",
  "prompt": "Read:\n{{document}}\nAsk as {{ persona }}.",
  "unanswerable_prompt": "Read:\n{{document}}\nAsk, as {{persona}}, what none of them answers.",
  "judge": {
    "endpoint": "http://127.0.0.1:8082/v1/",
    "model": {"id": "judge", "file_sha256": "00000000000000000000000000000000000000000000000000000000000000CD", "family": "family-b"},
    "sampling": {"temperature": 0, "max_tokens": 300},
    "rubric": "Be strict."
  }
}`

// documents is a corpus of n documents named d0, d1 and so on.
func documents(n int) *corpus.Corpus {
	c := &corpus.Corpus{SHA256: strings.Repeat("c", 64)}
	for i := range n {
		c.Documents = append(c.Documents, corpus.Document{ID: fmt.Sprintf("d%d", i), Text: fmt.Sprintf("Text of document %d.", i)})
	}
	return c
}

// qaRecipe parses the text and gives it a corpus of n documents.
func qaRecipe(t *testing.T, text string, n int) *Recipe {
	t.Helper()
	r, err := Parse([]byte(text))
	if err != nil {
		t.Fatal(err)
	}
	if err := r.SetCorpus(documents(n)); err != nil {
		t.Fatal(err)
	}
	return r
}

func ids(s Sample) []string {
	var got []string
	for _, d := range s.Documents {
		got = append(got, d.ID)
	}
	return got
}

func unanswerable(r *Recipe) []int {
	got := []int{}
	for i := range r.Records() {
		if !r.Sample(i).Answerable {
			got = append(got, i)
		}
	}
	return got
}

func TestParseQA(t *testing.T) {
	r := qaRecipe(t, qaBase, 5)
	if r.Kind != "qa" || r.Records() != 20 || r.Model.Family != "family-a" || r.Corpus != "docs/corpus.jsonl" {
		t.Errorf("recipe = %+v", r)
	}
	if r.Judge.Endpoint != "http://127.0.0.1:8082/v1" || r.Judge.Model.FileSHA256 != "00000000000000000000000000000000000000000000000000000000000000cd" {
		t.Errorf("judge = %+v, want the endpoint without its last slash and the hash in lower case", r.Judge)
	}
	if r.Documents().SHA256 != strings.Repeat("c", 64) {
		t.Errorf("Documents() = %+v", r.Documents())
	}
	for i := range r.Records() {
		raw, compiled := r.ReplySchema(i)
		wantRaw, wantCompiled := qa.AnswerableSchema, qa.Answerable
		if !r.Sample(i).Answerable {
			wantRaw, wantCompiled = qa.UnanswerableSchema, qa.Unanswerable
		}
		if string(raw) != wantRaw || compiled != wantCompiled {
			t.Errorf("record %d: schema %s", i, raw)
		}
		if r.SeedFor(i) != 42+int64(i) {
			t.Errorf("record %d: seed %d", i, r.SeedFor(i))
		}
	}

	// Without the optional members: every record is answerable and has no categories.
	plain := `{"kind":"qa","name":"n","endpoint":"http://127.0.0.1:1/v1","model":{"id":"m","file_sha256":"` + strings.Repeat("a", 64) + `","family":"f"},"sampling":{"max_tokens":8},"corpus":"c.jsonl","count":3,"prompt":"{{document}}"}`
	r = qaRecipe(t, plain, 1)
	for i := range 3 {
		s := r.Sample(i)
		if !s.Answerable || !reflect.DeepEqual(ids(s), []string{"d0"}) || len(s.Categories) != 0 {
			t.Errorf("record %d of the plain recipe: %+v", i, s)
		}
		if _, user := r.Prompts(i); user != "Text of document 0." {
			t.Errorf("record %d: prompt %q", i, user)
		}
	}
	none := qaRecipe(t, swap(t, plain, `"count":3`, `"count":0`), 0)
	if none.Records() != 0 {
		t.Errorf("count 0: %d records", none.Records())
	}
}

func TestParseQARefuses(t *testing.T) {
	cases := []struct {
		name string
		text string
		want string
	}{
		{"a schema", swap(t, qaBase, `"count": 20,`, `"count": 20, "schema": {},`), "schema is not a member of a qa recipe: the tool owns the schema of the replies"},
		{"inputs", swap(t, qaBase, `"count": 20,`, `"count": 20, "inputs": [],`), "inputs is a member of record recipes only"},
		{"per_input", swap(t, qaBase, `"count": 20,`, `"count": 20, "per_input": 2,`), "per_input is a member of record recipes only"},
		{"a schema that is null", swap(t, qaBase, `"count": 20,`, `"count": 20, "schema": null,`), "schema is not a member of a qa recipe: the tool owns the schema of the replies"},
		{"inputs that are null", swap(t, qaBase, `"count": 20,`, `"count": 20, "inputs": null,`), "inputs is a member of record recipes only"},
		{"per_input that is null", swap(t, qaBase, `"count": 20,`, `"count": 20, "per_input": null,`), "per_input is a member of record recipes only"},
		{"no family", swap(t, qaBase, `, "family": "family-a"`, ``), "model.family is missing"},
		{"no corpus", swap(t, qaBase, `"corpus": "docs/corpus.jsonl",`, ``), "corpus is missing"},
		{"a corpus above the folder", swap(t, qaBase, `"docs/corpus.jsonl"`, `"../corpus.jsonl"`), "corpus must stay inside the folder of the recipe file"},
		{"an absolute corpus", swap(t, qaBase, `"docs/corpus.jsonl"`, `"/srv/corpus.jsonl"`), "corpus must be relative to the folder of the recipe file"},
		{"a corpus on a drive", swap(t, qaBase, `"docs/corpus.jsonl"`, `"C:/corpus.jsonl"`), "corpus must be a path with forward slashes"},
		{"a corpus on a share", swap(t, qaBase, `"docs/corpus.jsonl"`, `"\\\\server\\share\\corpus.jsonl"`), "corpus must be a path with forward slashes"},
		{"no count", swap(t, qaBase, `"count": 20,`, ``), "count is missing"},
		{"a negative count", swap(t, qaBase, `"count": 20`, `"count": -1`), "count must not be negative"},
		{"too many records", swap(t, qaBase, `"count": 20`, `"count": 100001`), "more than 100000 records in one recipe"},
		{"a count that is no integer", swap(t, qaBase, `"count": 20`, `"count": 2.5`), "cannot unmarshal number 2.5"},
		{"a seed too high for the last record", swap(t, qaBase, `"seed": 42`, `"seed": 2147483630`), "seed must be at least 0 and at most 2147483647 for the last record"},
		{"a category named like the document", swap(t, qaBase, `"name": "persona"`, `"name": "document"`), "categories[1].name is the placeholder of the document"},
		{"a category name that is no placeholder", swap(t, qaBase, `"name": "persona"`, `"name": "the persona"`), "categories[1].name must be a placeholder name"},
		{"a category without a name", swap(t, qaBase, `"name": "persona", `, ``), "categories[1].name must be a placeholder name"},
		{"a category twice", swap(t, qaBase, `"name": "persona"`, `"name": "type"`), "category type is there twice"},
		{"a category without values", swap(t, qaBase, `[{"value": "a novice", "weight": 1}, {"value": "an expert", "weight": 1}]`, `[]`), "category persona has no values"},
		{"an empty value", swap(t, qaBase, `"value": "an expert"`, `"value": ""`), "category persona: value 1 must be 1 to 256 bytes"},
		{"a value twice", swap(t, qaBase, `"value": "an expert"`, `"value": "a novice"`), "category persona: value 1 is there twice"},
		{"a weight of zero", swap(t, qaBase, `"weight": 3`, `"weight": 0`), "category type: the weight of value 0 must be an integer from 1 to 1000000"},
		{"a negative weight", swap(t, qaBase, `"weight": 3`, `"weight": -3`), "category type: the weight of value 0 must be an integer from 1 to 1000000"},
		{"no weight", swap(t, qaBase, `{"value": "factual", "weight": 3}`, `{"value": "factual"}`), "category type: the weight of value 0 must be an integer from 1 to 1000000"},
		{"a weight that is no integer", swap(t, qaBase, `"weight": 3`, `"weight": 1.5`), "cannot unmarshal number 1.5"},
		{"a weight too large", swap(t, qaBase, `"weight": 3`, `"weight": 1000001`), "category type: the weight of value 0 must be an integer from 1 to 1000000"},
		{"an unknown field of a value", swap(t, qaBase, `"weight": 3`, `"weight": 3, "share": 1`), `unknown field "share"`},
		{"a field of a value in capitals", swap(t, qaBase, `"weight": 3`, `"Weight": 3`), `unknown field "Weight"`},
		{"a field of a category in capitals", swap(t, qaBase, `"name": "persona"`, `"Name": "persona"`), `unknown field "Name"`},
		{"no share", swap(t, qaBase, `"share": 0.25, `, ``), "unanswerable.share is missing"},
		{"a share above one", swap(t, qaBase, `"share": 0.25`, `"share": 1.01`), "unanswerable.share must be from 0 to 1"},
		{"a negative share", swap(t, qaBase, `"share": 0.25`, `"share": -0.1`), "unanswerable.share must be from 0 to 1"},
		{"a share just above one", swap(t, qaBase, `"share": 0.25`, `"share": 1.0000000000000000000001`), "unanswerable.share must be from 0 to 1"},
		{"a share just below zero", swap(t, qaBase, `"share": 0.25`, `"share": -0.0000000000000000000001`), "unanswerable.share must be from 0 to 1"},
		{"a share that is null", swap(t, qaBase, `"share": 0.25`, `"share": null`), "unanswerable.share is missing"},
		{"a share with an exponent", swap(t, qaBase, `"share": 0.25`, `"share": 2.5e-1`), "unanswerable.share must be a plain decimal number such as 0.25, without an exponent, of at most 32 characters"},
		{"a share of one with an exponent", swap(t, qaBase, `"share": 0.25`, `"share": 1E0`), "unanswerable.share must be a plain decimal number"},
		{"a share with more digits than the bound", swap(t, qaBase, `"share": 0.25`, `"share": 0.`+strings.Repeat("3", 31)), "unanswerable.share must be a plain decimal number"},
		{"a share as text", swap(t, qaBase, `"share": 0.25`, `"share": "0.25"`), "unanswerable.share must be a plain decimal number"},
		{"a share that is no number", swap(t, qaBase, `"share": 0.25`, `"share": true`), "unanswerable.share must be a plain decimal number"},
		{"a share that is a list", swap(t, qaBase, `"share": 0.25`, `"share": [0.25]`), "unanswerable.share must be a plain decimal number"},
		{"no number of documents", swap(t, qaBase, `, "documents": 2`, ``), "unanswerable.documents is missing"},
		{"no documents", swap(t, qaBase, `"documents": 2`, `"documents": 0`), "unanswerable.documents must be from 1 to 4"},
		{"too many documents", swap(t, qaBase, `"documents": 2`, `"documents": 5`), "unanswerable.documents must be from 1 to 4"},
		{"a field of unanswerable in capitals", swap(t, qaBase, `"share": 0.25`, `"Share": 0.25`), `unknown field "Share"`},
		{"no prompt", swap(t, qaBase, `"prompt": "Read:\n{{document}}\nAsk as {{ persona }}.",`, ``), "prompt is missing"},
		{"a prompt without the document", swap(t, qaBase, `"prompt": "Read:\n{{document}}\nAsk`, `"prompt": "Read nothing.\nAsk`), "prompt lacks the {{document}} placeholder"},
		{"no unanswerable prompt", swap(t, qaBase, `"unanswerable_prompt": "Read:\n{{document}}\nAsk, as {{persona}}, what none of them answers.",`, ``), "unanswerable_prompt is missing"},
		{"an unanswerable prompt without the documents", swap(t, qaBase, `"unanswerable_prompt": "Read:\n{{document}}\n`, `"unanswerable_prompt": "Read:\n`), "unanswerable_prompt lacks the {{document}} placeholder"},
		{"an unanswerable prompt without the member", swap(t, qaBase, `"unanswerable": {"share": 0.25, "documents": 2},`, ``), "unanswerable_prompt needs the unanswerable member"},
		{"a placeholder nothing fills", swap(t, qaBase, `Ask as {{ persona }}.`, `Ask as {{ role }}.`), "prompt has {{role}}, which is neither {{document}} nor a category"},
		{"a placeholder nothing fills in the system text", swap(t, qaBase, `You write {{type}} questions.`, `You write {{kind}} questions.`), "system has {{kind}}, which is neither {{document}} nor a category"},
		{"a judge without an endpoint", swap(t, qaBase, `"endpoint": "http://127.0.0.1:8082/v1/",`, ``), "judge.endpoint is missing"},
		{"a judge endpoint with a query", swap(t, qaBase, `8082/v1/"`, `8082/v1?key=1"`), "judge.endpoint must not carry credentials, a query or a fragment"},
		{"a judge without a model id", swap(t, qaBase, `"id": "judge", `, ``), "judge.model.id is missing"},
		{"a judge without a file hash", swap(t, qaBase, `, "file_sha256": "00000000000000000000000000000000000000000000000000000000000000CD"`, ``), "judge.model.file_sha256 is missing"},
		{"a judge file hash that is none", swap(t, qaBase, `00000000000000000000000000000000000000000000000000000000000000CD`, `REPLACE-WITH-THE-SHA256-OF-THE-MODEL-FILE`), "judge.model.file_sha256 must be 64 hex characters"},
		{"a judge without a family", swap(t, qaBase, `, "family": "family-b"`, ``), "judge.model.family is missing"},
		{"a judge family that is no name", swap(t, qaBase, `"family": "family-b"`, `"family": "family b"`), "judge.model.family must be 1 to 64 letters, digits, '_' or '-'"},
		{"a judge without max_tokens", swap(t, qaBase, `{"temperature": 0, "max_tokens": 300}`, `{"temperature": 0}`), "judge.sampling.max_tokens must be positive"},
		{"a judge without room for its reason", swap(t, qaBase, `"max_tokens": 300`, `"max_tokens": 255`), "judge.sampling.max_tokens must be at least 256"},
		{"a rubric that is too long", swap(t, qaBase, `"Be strict."`, `"`+strings.Repeat("r", 16<<10+1)+`"`), "judge.rubric must be at most 16384 bytes"},
		{"an unknown field of the judge", swap(t, qaBase, `"rubric": "Be strict."`, `"rubric": "Be strict.", "threshold": 0.5`), `unknown field "threshold"`},
		{"a field of the judge's model in capitals", swap(t, qaBase, `"id": "judge"`, `"ID": "judge"`), `unknown field "ID"`},
		{"a field of the judge's sampling in capitals", swap(t, qaBase, `"max_tokens": 300`, `"Max_Tokens": 300`), `unknown field "Max_Tokens"`},
		{"a member of the judge twice", swap(t, qaBase, `"rubric": "Be strict."`, `"rubric": "Be strict.", "rubric": "Be lenient."`), "$.judge.rubric: duplicate member"},
		{"qa as task", swap(t, qaBase, `"kind": "qa"`, `"kind": "task"`), "tasks must contain"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse([]byte(tc.text))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("err = %v, want it to contain %q", err, tc.want)
			}
		})
	}
}

func TestCorpusMustGiveWhatTheRecipeSamples(t *testing.T) {
	r, err := Parse([]byte(qaBase))
	if err != nil {
		t.Fatal(err)
	}
	if err := r.SetCorpus(documents(0)); err == nil || err.Error() != "has no documents" {
		t.Errorf("an empty corpus: err = %v", err)
	}
	if err := r.SetCorpus(documents(1)); err == nil || err.Error() != "has 1 documents, fewer than the 2 an unanswerable record samples" {
		t.Errorf("one document for records that sample two: err = %v", err)
	}
	if err := r.SetCorpus(documents(2)); err != nil {
		t.Errorf("two documents: %v", err)
	}
	// With no unanswerable record, one document is enough whatever the member says.
	allAnswerable, err := Parse([]byte(swap(t, qaBase, `"share": 0.25`, `"share": 0`)))
	if err != nil {
		t.Fatal(err)
	}
	if err := allAnswerable.SetCorpus(documents(1)); err != nil {
		t.Errorf("share 0 and one document: %v", err)
	}
	record, err := Parse([]byte(base))
	if err != nil {
		t.Fatal(err)
	}
	if err := record.SetCorpus(documents(1)); err == nil {
		t.Error("a record recipe took a corpus")
	}
}

func TestSameSeedSamplesTheSameAndAnotherSeedDiffers(t *testing.T) {
	first, second := qaRecipe(t, qaBase, 5), qaRecipe(t, qaBase, 5)
	other := qaRecipe(t, swap(t, qaBase, `"seed": 42`, `"seed": 43`), 5)
	differs := false
	for i := range first.Records() {
		a, b, c := first.Sample(i), second.Sample(i), other.Sample(i)
		if !reflect.DeepEqual(a, b) {
			t.Errorf("record %d: the same recipe sampled %+v and then %+v", i, a, b)
		}
		differs = differs || !reflect.DeepEqual(a, c)
	}
	if !differs {
		t.Error("another seed sampled the same documents, categories and unanswerable records")
	}
	if a, c := unanswerable(first), unanswerable(other); reflect.DeepEqual(a, c) {
		t.Errorf("both seeds make the records %v unanswerable", a)
	}

	// Pinned: these are SHA-256 draws, so no Go release and no platform may change them.
	if got, want := unanswerable(first), []int{7, 13, 15, 16, 18}; !reflect.DeepEqual(got, want) {
		t.Errorf("unanswerable records %v, want %v", got, want)
	}
	pinned := map[int]string{
		0: "true [d2] [{type factual} {persona an expert}]",
		4: "true [d1] [{type how-to} {persona a novice}]",
		7: "false [d3 d1] [{type how-to} {persona a novice}]",
	}
	for i, want := range pinned {
		s := first.Sample(i)
		if got := fmt.Sprintf("%v %v %v", s.Answerable, ids(s), s.Categories); got != want {
			t.Errorf("record %d sampled %s, want %s", i, got, want)
		}
	}
}

func TestUnanswerableShareIsExact(t *testing.T) {
	cases := []struct {
		count int
		share string
		want  int
	}{
		{20, "0", 0}, {20, "1", 20}, {20, "0.25", 5}, {10, "0.25", 3}, {7, "0.5", 4}, {3, "0.1", 0}, {3, "0.2", 1}, {1, "0.5", 1}, {0, "1", 0}, {1000, "0.333", 333},
		// A half rounds up on the decimal as written: the binary fraction nearest to 0.29 is below it, and 50 times that is below 14.5.
		{50, "0.29", 15}, {50, "0.3", 15}, {3, "0.5", 2}, {50, "0.0", 0}, {50, "1.000", 50}, {100000, "0.000005", 1}, {100000, "0.0000049999999999999999999999", 0},
		// Zero by its value, whatever its sign says.
		{20, "-0", 0}, {20, "-0.00", 0},
	}
	for _, tc := range cases {
		text := swap(t, swap(t, qaBase, `"count": 20`, fmt.Sprintf(`"count": %d`, tc.count)), `"share": 0.25`, `"share": `+tc.share)
		r := qaRecipe(t, text, 5)
		got := unanswerable(r)
		if len(got) != tc.want {
			t.Errorf("count %d, share %s: %d unanswerable records, want %d", tc.count, tc.share, len(got), tc.want)
		}
		for _, i := range got {
			if s := r.Sample(i); len(s.Documents) != 2 || s.Documents[0].ID == s.Documents[1].ID {
				t.Errorf("unanswerable record %d sampled %v, want two different documents", i, ids(s))
			}
		}
	}
	// Share 0 and share 1 are the whole set, whatever the seed.
	for _, seed := range []string{"0", "1", "999"} {
		all := qaRecipe(t, swap(t, swap(t, qaBase, `"seed": 42`, `"seed": `+seed), `"share": 0.25`, `"share": 1`), 5)
		none := qaRecipe(t, swap(t, swap(t, qaBase, `"seed": 42`, `"seed": `+seed), `"share": 0.25`, `"share": 0`), 5)
		for i := range 20 {
			if all.Sample(i).Answerable || !none.Sample(i).Answerable {
				t.Errorf("seed %s, record %d: share 1 answerable %v, share 0 answerable %v", seed, i, all.Sample(i).Answerable, none.Sample(i).Answerable)
			}
		}
	}
}

func TestWeightsAreHonouredOverALargeCount(t *testing.T) {
	const count = 60000
	text := swap(t, swap(t, qaBase, `"count": 20`, fmt.Sprintf(`"count": %d`, count)), `"documents": 2`, `"documents": 4`)
	r := qaRecipe(t, text, 5)
	values, documents, positions := map[string]int{}, map[string]int{}, map[string]int{}
	answerable := 0
	for i := range count {
		s := r.Sample(i)
		for _, choice := range s.Categories {
			values[choice.Name+"="+choice.Value]++
		}
		if len(s.Categories) != 2 || s.Categories[0].Name != "type" || s.Categories[1].Name != "persona" {
			t.Fatalf("record %d: categories %v, want one value of each in the recipe's order", i, s.Categories)
		}
		if s.Answerable {
			answerable++
			documents[s.Documents[0].ID]++
			continue
		}
		seen := map[string]bool{}
		for position, d := range s.Documents {
			seen[d.ID] = true
			positions[fmt.Sprintf("%d:%s", position, d.ID)]++
		}
		if len(s.Documents) != 4 || len(seen) != 4 {
			t.Fatalf("unanswerable record %d sampled %v, want four different documents", i, ids(s))
		}
	}
	if answerable != count*3/4 {
		t.Errorf("%d answerable records, want exactly %d", answerable, count*3/4)
	}
	// Five standard errors of a share drawn that many times: the draws are fixed by the seed, so this never flakes, and a wrong weight is far outside it.
	near := func(what string, got int, of int, want float64) {
		t.Helper()
		margin := 5 * math.Sqrt(want*(1-want)/float64(of))
		if share := float64(got) / float64(of); math.Abs(share-want) > margin {
			t.Errorf("%s: %.4f of %d, want %.4f within %.4f", what, share, of, want, margin)
		}
	}
	near("type factual, weight 3 of 4", values["type=factual"], count, 0.75)
	near("type how-to, weight 1 of 4", values["type=how-to"], count, 0.25)
	near("persona a novice, weight 1 of 2", values["persona=a novice"], count, 0.5)
	near("persona an expert, weight 1 of 2", values["persona=an expert"], count, 0.5)
	for n := range 5 {
		id := fmt.Sprintf("d%d", n)
		near("document "+id+" of an answerable record", documents[id], answerable, 0.2)
		// Without replacement, every document is as likely at every position.
		for position := range 4 {
			near(fmt.Sprintf("document %s at position %d of an unanswerable record", id, position), positions[fmt.Sprintf("%d:%s", position, id)], count-answerable, 0.2)
		}
	}
}

func TestAddingACategoryChangesNoOtherChoice(t *testing.T) {
	before := qaRecipe(t, qaBase, 5)
	after := qaRecipe(t, swap(t, qaBase, `"name": "persona"`, `"name": "tone", "values": [{"value": "dry", "weight": 1}, {"value": "warm", "weight": 1}]}, {"name": "persona"`), 5)
	for i := range before.Records() {
		a, b := before.Sample(i), after.Sample(i)
		if a.Answerable != b.Answerable || !reflect.DeepEqual(ids(a), ids(b)) || a.Categories[0] != b.Categories[0] || a.Categories[1] != b.Categories[2] {
			t.Errorf("record %d: %+v became %+v", i, a, b)
		}
	}
}

func TestQAPrompts(t *testing.T) {
	r, err := Parse([]byte(qaBase))
	if err != nil {
		t.Fatal(err)
	}
	// A document that looks like a template is text: nothing in it is filled.
	c := documents(5)
	for i := range c.Documents {
		c.Documents[i].Text = fmt.Sprintf("Document %d says {{persona}} and {{document}}.", i)
	}
	if err := r.SetCorpus(c); err != nil {
		t.Fatal(err)
	}
	sawBoth := map[bool]bool{}
	for i := range r.Records() {
		s := r.Sample(i)
		sawBoth[s.Answerable] = true
		system, user := r.Prompts(i)
		if want := "You write " + s.Categories[0].Value + " questions."; system != want {
			t.Errorf("record %d: system %q, want %q", i, system, want)
		}
		want := "Read:\n" + s.Documents[0].Text + "\nAsk as " + s.Categories[1].Value + "."
		if !s.Answerable {
			want = "Read:\nDocument 1:\n" + s.Documents[0].Text + "\n\nDocument 2:\n" + s.Documents[1].Text + "\nAsk, as " + s.Categories[1].Value + ", what none of them answers."
		}
		if user != want {
			t.Errorf("record %d: prompt %q, want %q", i, user, want)
		}
	}
	if !sawBoth[true] || !sawBoth[false] {
		t.Fatal("the recipe has not both kinds of record")
	}
}

func TestJudgeWith(t *testing.T) {
	r := qaRecipe(t, qaBase, 5)
	judge, err := r.JudgeWith(JudgeOverride{})
	if err != nil || !reflect.DeepEqual(judge, r.Judge) {
		t.Fatalf("without overrides: %+v, %v; want the recipe's judge", judge, err)
	}
	const otherHash = "11111111111111111111111111111111111111111111111111111111111111EF"
	judge, err = r.JudgeWith(JudgeOverride{Endpoint: "https://judge.example.invalid/v1/", ModelID: "other-judge", FileSHA256: otherHash, Family: "family-c"})
	if err != nil {
		t.Fatal(err)
	}
	if judge.Endpoint != "https://judge.example.invalid/v1" || judge.Model.ID != "other-judge" || judge.Model.FileSHA256 != strings.ToLower(otherHash) || judge.Model.Family != "family-c" {
		t.Errorf("with every override: %+v", judge)
	}
	if judge.Rubric != "Be strict." || judge.Sampling.MaxTokens != 300 {
		t.Errorf("an override changed what it does not name: %+v", judge)
	}
	if r.Judge.Model.ID != "judge" || r.Judge.Endpoint != "http://127.0.0.1:8082/v1" {
		t.Errorf("the overrides changed the recipe: %+v", r.Judge)
	}

	generatorHash := "00000000000000000000000000000000000000000000000000000000000000AB"
	cases := []struct {
		name     string
		text     string
		override JudgeOverride
		want     string
	}{
		{"the generator's family", swap(t, qaBase, `"family": "family-b"`, `"family": "family-a"`), JudgeOverride{}, `the judge is of the generator's family "family-a"`},
		{"the generator's family in capitals", swap(t, qaBase, `"family": "family-b"`, `"family": "FAMILY-A"`), JudgeOverride{}, `the judge is of the generator's family "family-a"`},
		{"the generator's family from a flag", qaBase, JudgeOverride{Family: "Family-A"}, `the judge is of the generator's family "family-a"`},
		{"the generator's model id", swap(t, qaBase, `"id": "judge"`, `"id": "generator"`), JudgeOverride{}, `the judge has the generator's model id "generator"`},
		{"the generator's model id from a flag", qaBase, JudgeOverride{ModelID: "Generator"}, `the judge has the generator's model id "generator"`},
		{"the generator's file hash", swap(t, qaBase, `00000000000000000000000000000000000000000000000000000000000000CD`, `00000000000000000000000000000000000000000000000000000000000000ab`), JudgeOverride{}, "the judge has the generator's model file hash"},
		{"the generator's file hash from a flag", qaBase, JudgeOverride{FileSHA256: generatorHash}, "the judge has the generator's model file hash"},
		{"a flag that is no hash", qaBase, JudgeOverride{FileSHA256: "abc"}, "judge.model.file_sha256 must be 64 hex characters"},
		{"a flag that is no endpoint", qaBase, JudgeOverride{Endpoint: "localhost"}, "judge.endpoint must be an absolute http or https URL"},
		{"a flag that is no family", qaBase, JudgeOverride{Family: "two words"}, "judge.model.family must be 1 to 64 letters, digits, '_' or '-'"},
		{"no judge member", qaBase[:strings.Index(qaBase, `,
  "judge"`)] + "\n}", JudgeOverride{ModelID: "other", Family: "family-c"}, "the recipe has no judge member"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			judge, err := qaRecipe(t, tc.text, 5).JudgeWith(tc.override)
			if err == nil || !strings.HasPrefix(err.Error(), tc.want) {
				t.Errorf("JudgeWith = %+v, %v; want an error starting with %q", judge, err, tc.want)
			}
		})
	}
	record, err := Parse([]byte(base))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := record.JudgeWith(JudgeOverride{}); err == nil || err.Error() != "the judge pass is for qa recipes, this one is of kind record" {
		t.Errorf("a record recipe: err = %v", err)
	}
}

func TestLoadQA(t *testing.T) {
	example := filepath.Join("..", "..", "examples", "handbook.json")
	// As shipped the example names no model file, so it must not run.
	_, err := Load(example)
	if want := "recipe " + example + ": model.file_sha256 must be 64 hex characters"; err == nil || err.Error() != want {
		t.Fatalf("the example as shipped: err = %v, want %q", err, want)
	}

	// With both placeholders replaced as the README says, it is a valid recipe with its corpus beside it.
	shipped, err := os.ReadFile(example)
	if err != nil {
		t.Fatal(err)
	}
	const placeholder = "REPLACE-WITH-THE-SHA256-OF-THE-MODEL-FILE"
	if strings.Count(string(shipped), placeholder) != 2 {
		t.Fatalf("the example has the placeholder %d times, want it for the generator and for the judge", strings.Count(string(shipped), placeholder))
	}
	filled := strings.Replace(string(shipped), placeholder, strings.Repeat("a", 64), 1)
	filled = strings.Replace(filled, placeholder, strings.Repeat("b", 64), 1)
	dir := t.TempDir()
	recipeFile := filepath.Join(dir, "handbook.json")
	if err := os.WriteFile(recipeFile, []byte(filled), 0o644); err != nil {
		t.Fatal(err)
	}
	// The corpus is looked for beside the recipe, and nowhere else.
	_, err = Load(recipeFile)
	if err == nil || !strings.HasPrefix(err.Error(), "recipe "+recipeFile+": corpus handbook.jsonl: ") {
		t.Fatalf("without its corpus: err = %v", err)
	}
	documents, err := os.ReadFile(filepath.Join("..", "..", "examples", "handbook.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "handbook.jsonl"), documents, 0o644); err != nil {
		t.Fatal(err)
	}
	r, err := Load(recipeFile)
	if err != nil {
		t.Fatal(err)
	}
	if r.Records() != 12 || len(r.Documents().Documents) != 5 || len(unanswerable(r)) != 3 {
		t.Errorf("the example: %d records, %d documents, %d unanswerable; want 12, 5 and 3", r.Records(), len(r.Documents().Documents), len(unanswerable(r)))
	}
	if _, err := r.JudgeWith(JudgeOverride{}); err != nil {
		t.Errorf("the example's judge: %v", err)
	}

	// A corpus error names the recipe, the corpus and the line.
	if err := os.WriteFile(filepath.Join(dir, "handbook.jsonl"), append(documents, "not a document\n"...), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err = Load(recipeFile)
	if want := "recipe " + recipeFile + ": corpus handbook.jsonl: line 6 is not one JSON object"; err == nil || !strings.HasPrefix(err.Error(), want) {
		t.Errorf("a bad corpus line: err = %v, want it to start with %q", err, want)
	}
}

// misplaced is the one refusal of a qa recipe that is not a file of its own folder.
func misplaced(path string) string {
	return "recipe " + path + ": a qa recipe must be a regular file in its own folder: its corpus is read beside it"
}

// smallQA is a qa recipe of one record over the corpus c.jsonl beside it.
func smallQA(name string) string {
	return `{"kind":"qa","name":"` + name + `","endpoint":"http://127.0.0.1:1/v1","model":{"id":"m","file_sha256":"` + strings.Repeat("a", 64) + `","family":"f"},"sampling":{"max_tokens":8},"corpus":"c.jsonl","count":1,"prompt":"{{document}}"}`
}

// smallCorpus is a corpus of one document with that id.
func smallCorpus(id string) string {
	return `{"id":"` + id + `","text":"Text."}` + "\n"
}

func TestRecipeFileIsReadInsideItsFolder(t *testing.T) {
	top := t.TempDir()
	folder, outside := filepath.Join(top, "recipes"), filepath.Join(top, "outside")
	// Neither corpus is a corpus: one that is read shows in the error.
	for _, dir := range []string{folder, outside} {
		if err := os.MkdirAll(filepath.Join(dir, "docs"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "docs", "corpus.jsonl"), []byte("not a document\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for file, text := range map[string]string{
		filepath.Join(folder, "real.json"):    base,
		filepath.Join(folder, "real-qa.json"): qaBase,
		filepath.Join(outside, "recipe.json"): base,
		filepath.Join(outside, "qa.json"):     qaBase,
		filepath.Join(outside, "noted.json"):  swap(t, qaBase, `"seed": 42,`, `"seed": 42, "note": 1,`),
	} {
		if err := os.WriteFile(file, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// Only the first link may skip the test: once links can be made here, a later failure is a broken fixture.
	made := false
	link := func(target, name string) string {
		t.Helper()
		path := filepath.Join(folder, name)
		if err := os.Symlink(target, path); err != nil {
			if made {
				t.Fatal(err)
			}
			t.Skipf("no link can be created here: %v", err)
		}
		made = true
		return path
	}
	// A link to a file of the same folder is the folder's own file.
	inside := link("real.json", "linked.json")
	if r, err := Load(inside); err != nil || r.Name != "postings" {
		t.Errorf("a link to a file of the folder: %+v, %v", r, err)
	}
	// For a qa recipe too: it gets as far as the corpus of its folder.
	insideQA := link("real-qa.json", "linked-qa.json")
	if r, err := Load(insideQA); err == nil || !strings.HasPrefix(err.Error(), "recipe "+insideQA+": corpus docs/corpus.jsonl: line 1 ") {
		t.Errorf("a qa recipe that is a link to a file of the folder: %+v, %v; want the corpus of the folder read", r, err)
	}
	// One that leads out of it is read by its path: a record recipe reads nothing beside it.
	leaving := link(filepath.Join("..", "outside", "recipe.json"), "recipe.json")
	if r, err := Load(leaving); err != nil || r.Name != "postings" || r.Kind != "record" {
		t.Errorf("a record recipe that is a link out of the folder: %+v, %v; want it read", r, err)
	}
	// A qa recipe is not: its corpus would be the one beside the link. Neither corpus is read.
	leavingQA := link(filepath.Join("..", "outside", "qa.json"), "qa.json")
	if r, err := Load(leavingQA); err == nil || err.Error() != misplaced(leavingQA) {
		t.Errorf("a qa recipe that is a link out of the folder: %+v, %v; want %s", r, err, misplaced(leavingQA))
	}
	// A file that is no recipe is refused as the file at any path is, before the question of its folder.
	noted := link(filepath.Join("..", "outside", "noted.json"), "noted.json")
	if r, err := Load(noted); err == nil || err.Error() != "recipe "+noted+`: json: unknown field "note"` {
		t.Errorf("a link out of the folder to a file that is no recipe: %+v, %v", r, err)
	}
	// A link that leads nowhere is still a file that cannot be read, named by its path.
	dangling := link(filepath.Join("..", "outside", "missing.json"), "dangling.json")
	if r, err := Load(dangling); err == nil || !strings.HasPrefix(err.Error(), "recipe: open "+dangling+": ") {
		t.Errorf("a link to nothing: %+v, %v; want the file refused, named by its path", r, err)
	}
}

func TestRecipePathIsResolvedAsTheSystemResolvesIt(t *testing.T) {
	top := t.TempDir()
	here, there := filepath.Join(top, "here"), filepath.Join(top, "there")
	for _, dir := range []string{filepath.Join(here, "plain"), filepath.Join(there, "sub")} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	// In each folder a record recipe, a qa recipe and its corpus, all three named after the folder.
	for dir, name := range map[string]string{here: "here", there: "there"} {
		for file, text := range map[string]string{"recipe.json": swap(t, base, `"name": "postings"`, `"name": "`+name+`"`), "qa.json": smallQA(name), "c.jsonl": smallCorpus(name)} {
			if err := os.WriteFile(filepath.Join(dir, file), []byte(text), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	separator := string(os.PathSeparator)
	// Put together by hand: filepath.Join would clean the path, as the loader must not.
	through := func(folder, file string) string { return folder + separator + ".." + separator + file }
	t.Chdir(here)
	same := func(path string) {
		t.Helper()
		opened, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		// The recipe the system's own open reads at this path.
		want, err := Parse(opened)
		if err != nil {
			t.Fatal(err)
		}
		r, err := Load(path)
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		if r.Name != want.Name || r.Hash != want.Hash {
			t.Errorf("%s: the loader read the recipe %q, the system opens the recipe %q there", path, r.Name, want.Name)
		}
		// The corpus is the one beside the file the system opens, which is named as its recipe is.
		if r.Kind == "qa" && r.Documents().Documents[0].ID != want.Name {
			t.Errorf("%s: the corpus of the folder %q beside the recipe %q", path, r.Documents().Documents[0].ID, want.Name)
		}
	}
	for _, file := range []string{"recipe.json", "qa.json"} {
		for _, path := range []string{file, through("plain", file), here + separator + through("plain", file)} {
			same(path)
		}
	}
	// The link leads into the other folder: where the system follows it, ".." after it is that folder.
	if err := os.Symlink(filepath.Join(there, "sub"), filepath.Join(here, "link")); err != nil {
		t.Skipf("no link can be created here: %v", err)
	}
	for _, file := range []string{"recipe.json", "qa.json"} {
		for _, path := range []string{through("link", file), here + separator + through("link", file)} {
			same(path)
		}
	}
}

// opened hands the loader a folder that is open already, whatever folder it asks for.
func opened(root *os.Root) func(string) (*os.Root, error) {
	return func(string) (*os.Root, error) { return root, nil }
}

func TestCorpusIsReadFromTheFolderTheRecipeWasReadFrom(t *testing.T) {
	base := t.TempDir()
	first, second := filepath.Join(base, "first"), filepath.Join(base, "second")
	// same.json is one recipe in both folders; recipe.json and the corpus are each folder's own.
	for dir, name := range map[string]string{first: "one", second: "two"} {
		if err := os.Mkdir(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		for file, content := range map[string]string{"recipe.json": smallQA(name), "same.json": smallQA("same"), "c.jsonl": smallCorpus(name)} {
			if err := os.WriteFile(filepath.Join(dir, file), []byte(content), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	// Opened twice, one for each load below: the loader closes the folder it was handed.
	var roots [2]*os.Root
	for i := range roots {
		root, err := os.OpenRoot(first)
		if err != nil {
			t.Fatal(err)
		}
		defer root.Close()
		roots[i] = root
	}
	// After the folder was opened its path is made to lead to the other folder; where that cannot be done, the paths given below name the other folder all the same.
	at := second
	if os.Rename(first, filepath.Join(base, "moved")) == nil {
		if err := os.Rename(second, first); err != nil {
			t.Fatal(err)
		}
		at = first
	}
	// The path leads to another recipe than the opened folder holds: the corpus there is not this recipe's.
	path := filepath.Join(at, "recipe.json")
	if r, err := load(path, opened(roots[0])); err == nil || err.Error() != misplaced(path) {
		t.Errorf("a path that leads to another recipe than the opened folder holds: %+v, %v; want %s", r, err, misplaced(path))
	}
	// By the path alone, the folder that is there now.
	r, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if r.Name != "two" || r.Documents().Documents[0].ID != "two" {
		t.Errorf("by its path: recipe %q with the documents %+v, want those of the other folder", r.Name, r.Documents().Documents)
	}
	// The same recipe in both: the corpus is that of the folder that was opened, not of the one the path leads to.
	r, err = load(filepath.Join(at, "same.json"), opened(roots[1]))
	if err != nil {
		t.Fatal(err)
	}
	if r.Name != "same" || len(r.Documents().Documents) != 1 || r.Documents().Documents[0].ID != "one" {
		t.Errorf("recipe %q with the documents %+v, want the corpus of the folder that was opened", r.Name, r.Documents().Documents)
	}
}

func TestQARecipeMustBeTheFileOfItsFolder(t *testing.T) {
	dir := t.TempDir()
	folder, other, empty, taken := filepath.Join(dir, "folder"), filepath.Join(dir, "other"), filepath.Join(dir, "empty"), filepath.Join(dir, "taken")
	for _, each := range []string{filepath.Join(folder, "plain"), other, empty, filepath.Join(taken, "recipe.json")} {
		if err := os.MkdirAll(each, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	for file, content := range map[string]string{
		filepath.Join(folder, "recipe.json"): smallQA("asked"),
		filepath.Join(folder, "c.jsonl"):     smallCorpus("asked"),
		filepath.Join(folder, "record.json"): base,
		// The same recipe to the letter, but for a space.
		filepath.Join(other, "recipe.json"): strings.Replace(smallQA("asked"), `"count":1`, `"count": 1`, 1),
		filepath.Join(other, "c.jsonl"):     smallCorpus("other"),
	} {
		if err := os.WriteFile(file, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	in := func(dir string) func(string) (*os.Root, error) {
		return func(string) (*os.Root, error) { return os.OpenRoot(dir) }
	}
	path := filepath.Join(folder, "recipe.json")
	for _, tc := range []struct {
		name     string
		openRoot func(string) (*os.Root, error)
	}{
		{"other bytes at that name in the folder", in(other)},
		{"no file of that name in the folder", in(empty)},
		{"a folder of that name in the folder", in(taken)},
		{"a folder that cannot be opened", func(string) (*os.Root, error) { return nil, errors.New("not to be repeated") }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if r, err := load(path, tc.openRoot); err == nil || err.Error() != misplaced(path) {
				t.Errorf("load = %+v, %v; want %s", r, err, misplaced(path))
			}
		})
	}
	// A record recipe asks for no folder at all.
	r, err := load(filepath.Join(folder, "record.json"), func(string) (*os.Root, error) {
		t.Error("the folder of a record recipe was opened")
		return nil, errors.New("not to be repeated")
	})
	if err != nil || r.Kind != "record" {
		t.Errorf("a record recipe: %+v, %v; want it read by its path alone", r, err)
	}
	// The folder the loader opens is the path's as written, not cleaned, and the current one for a bare name.
	separator := string(os.PathSeparator)
	t.Chdir(folder)
	for path, want := range map[string]string{
		path:          folder + separator,
		"recipe.json": ".",
		"plain" + separator + ".." + separator + "recipe.json": "plain" + separator + ".." + separator,
	} {
		asked := ""
		r, err := load(path, func(folder string) (*os.Root, error) {
			asked = folder
			return os.OpenRoot(folder)
		})
		if err != nil || asked != want || r.Documents().Documents[0].ID != "asked" {
			t.Errorf("load(%q) opened the folder %q, %v; want %q and its corpus", path, asked, err, want)
		}
	}
}

// withBridge is the base recipe with a bridge member.
func withBridge(t *testing.T, member string) string {
	t.Helper()
	return swap(t, qaBase, `"seed": 42,`, `"seed": 42, "bridge": `+member+`,`)
}

func TestBridgeMember(t *testing.T) {
	r := qaRecipe(t, withBridge(t, `{"endpoint": "https://bridge.example.invalid:8443/v1/"}`), 5)
	if r.Bridge == nil || r.Bridge.Endpoint != "https://bridge.example.invalid:8443/v1" {
		t.Fatalf("bridge = %+v, want the endpoint without its last slash", r.Bridge)
	}
	// Another recipe, so another dataset: the hash is of the file's bytes.
	plain := qaRecipe(t, qaBase, 5)
	other := qaRecipe(t, withBridge(t, `{"endpoint": "https://bridge.example.invalid:8443/v2"}`), 5)
	if r.Hash == plain.Hash || r.Hash == other.Hash || plain.Bridge != nil {
		t.Errorf("hashes %s, %s, %s; the member must change the hash and be absent from a recipe without it", r.Hash, plain.Hash, other.Hash)
	}
	// A null is no member: the recipe runs without a bridge.
	if null := qaRecipe(t, withBridge(t, `null`), 5); null.Bridge != nil {
		t.Errorf("bridge = %+v for null", null.Bridge)
	}
}

func TestBridgeMemberIsRefused(t *testing.T) {
	for _, tc := range []struct{ name, member, want string }{
		{"no endpoint", `{}`, "bridge.endpoint is missing"},
		{"credentials", `{"endpoint": "http://user:secret@127.0.0.1:8090/v1"}`, "bridge.endpoint must not carry credentials, a query or a fragment"},
		{"a query", `{"endpoint": "http://127.0.0.1:8090/v1?token=abc"}`, "bridge.endpoint must not carry credentials, a query or a fragment"},
		{"a fragment", `{"endpoint": "http://127.0.0.1:8090/v1#x"}`, "bridge.endpoint must not carry credentials, a query or a fragment"},
		{"no base path", `{"endpoint": "http://127.0.0.1:8090"}`, "bridge.endpoint must include the API base path"},
		{"another scheme", `{"endpoint": "ftp://127.0.0.1:8090/v1"}`, "bridge.endpoint must be an absolute http or https URL"},
		{"a token", `{"endpoint": "http://127.0.0.1:8090/v1", "token": "abc"}`, `unknown field "token"`},
		{"a member in capitals", `{"Endpoint": "http://127.0.0.1:8090/v1"}`, `unknown field "Endpoint"`},
		{"an endpoint twice", `{"endpoint": "http://127.0.0.1:8090/v1", "endpoint": "http://127.0.0.1:8091/v1"}`, "$.bridge.endpoint: duplicate member"},
		{"a text", `"http://127.0.0.1:8090/v1"`, "cannot unmarshal string"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse([]byte(withBridge(t, tc.member)))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("err = %v, want it to contain %q", err, tc.want)
			}
			if err != nil && strings.Contains(err.Error(), "secret") {
				t.Errorf("the error repeats the credentials: %v", err)
			}
		})
	}
}
