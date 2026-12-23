package recipe

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

const base = `{
  "kind": "record",
  "name": "postings",
  "endpoint": "http://127.0.0.1:8081/v1",
  "model": {"id": "gpt-oss-20b", "file_sha256": "00000000000000000000000000000000000000000000000000000000000000AB"},
  "sampling": {"temperature": 0.8, "top_p": 0.95, "max_tokens": 512},
  "seed": 42,
  "system": "You write {{style}} postings.",
  "prompt": "Write a job posting for a {{role}} in {{ city }}.",
  "inputs": [
    {"role": "welder", "city": "Northbridge", "style": "short"},
    {"role": "baker", "city": "Eastmere", "style": "long"}
  ],
  "per_input": 3,
  "schema": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}
}`

func swap(t *testing.T, text, old, replacement string) string {
	t.Helper()
	if strings.Count(text, old) != 1 {
		t.Fatalf("%q is not in the recipe exactly once", old)
	}
	return strings.Replace(text, old, replacement, 1)
}

func TestParse(t *testing.T) {
	r, err := Parse([]byte(base))
	if err != nil {
		t.Fatal(err)
	}
	// The SHA-256 of base, computed with sha256sum.
	if want := "a7fb86ed1397430fb29ca76fd4a6601f8208d456b704eddb6326fe43fd43bcdb"; r.Hash != want {
		t.Errorf("Hash = %s, want %s, the SHA-256 of the file's bytes", r.Hash, want)
	}
	if r.Kind != "record" || r.Name != "postings" || r.Endpoint != "http://127.0.0.1:8081/v1" || r.Model.ID != "gpt-oss-20b" || r.Seed != 42 {
		t.Errorf("recipe = %+v", r)
	}
	if r.Model.FileSHA256 != "00000000000000000000000000000000000000000000000000000000000000ab" {
		t.Errorf("file hash %q, want it in lower case", r.Model.FileSHA256)
	}
	if *r.Sampling.Temperature != 0.8 || *r.Sampling.TopP != 0.95 || r.Sampling.MaxTokens != 512 {
		t.Errorf("sampling = %+v", r.Sampling)
	}
	if r.Records() != 6 {
		t.Fatalf("Records() = %d, want 6", r.Records())
	}
	if r.CompiledSchema() == nil {
		t.Error("no compiled schema")
	}
}

func TestRecordsRunInputByInputWithTheirOwnSeeds(t *testing.T) {
	r, err := Parse([]byte(base))
	if err != nil {
		t.Fatal(err)
	}
	welder := [2]string{"You write short postings.", "Write a job posting for a welder in Northbridge."}
	baker := [2]string{"You write long postings.", "Write a job posting for a baker in Eastmere."}
	want := []struct {
		prompts [2]string
		seed    int64
	}{{welder, 42}, {welder, 43}, {welder, 44}, {baker, 45}, {baker, 46}, {baker, 47}}
	for i, w := range want {
		system, user := r.Prompts(i)
		if system != w.prompts[0] || user != w.prompts[1] {
			t.Errorf("record %d: system %q, user %q", i, system, user)
		}
		if r.SeedFor(i) != w.seed {
			t.Errorf("record %d: seed %d, want %d", i, r.SeedFor(i), w.seed)
		}
	}
}

func TestDefaultsAndCounts(t *testing.T) {
	noInputs := `{"kind":"record","name":"n","endpoint":"https://models.example/v1/","model":{"id":"m","file_sha256":"00000000000000000000000000000000000000000000000000000000000000ab"},"sampling":{"max_tokens":8},"prompt":"Write {{ \"a\": 1 }} as JSON.","schema":{}}`
	r, err := Parse([]byte(noInputs))
	if err != nil {
		t.Fatal(err)
	}
	if r.Records() != 1 || r.Seed != 0 || r.SeedFor(0) != 0 {
		t.Errorf("records %d, seed %d: want one record with seed 0", r.Records(), r.Seed)
	}
	if r.Endpoint != "https://models.example/v1" {
		t.Errorf("endpoint %q, want the trailing slash removed", r.Endpoint)
	}
	if r.Sampling.Temperature != nil || r.Sampling.TopP != nil {
		t.Errorf("optional values were invented: %+v", r.Sampling)
	}
	if system, user := r.Prompts(0); system != "" || user != `Write {{ "a": 1 }} as JSON.` {
		t.Errorf("system %q, user %q: braces that are no placeholder must stay", system, user)
	}

	counts := map[string]int{
		swap(t, base, `"per_input": 3`, `"per_input": 0`):                            0,
		swap(t, base, `"per_input": 3,`, ``):                                         2,
		swap(t, base, `"per_input": 3`, `"per_input": 1`):                            2,
		swap(t, noInputs, `"prompt"`, `"inputs":[],"per_input":5,"prompt"`):          0,
		swap(t, noInputs, `"prompt"`, `"per_input":5,"prompt"`):                      5,
		swap(t, noInputs, `"prompt"`, `"inputs":[{},{}],"per_input":50000,"prompt"`): 100000,
		swap(t, noInputs, `"prompt"`, `"seed":2147483643,"per_input":5,"prompt"`):    5,
	}
	for text, want := range counts {
		r, err := Parse([]byte(text))
		if err != nil {
			t.Errorf("%s: %v", text, err)
			continue
		}
		if r.Records() != want {
			t.Errorf("%s: Records() = %d, want %d", text, r.Records(), want)
		}
	}
}

func TestAValueIsNotExpandedAgain(t *testing.T) {
	text := `{"kind":"record","name":"n","endpoint":"http://127.0.0.1:1/v1","model":{"id":"m","file_sha256":"00000000000000000000000000000000000000000000000000000000000000ab"},"sampling":{"max_tokens":8},"prompt":"{{a}} and {{b}}","inputs":[{"a":"{{b}}","b":"two"}],"schema":{}}`
	r, err := Parse([]byte(text))
	if err != nil {
		t.Fatal(err)
	}
	if _, user := r.Prompts(0); user != "{{b}} and two" {
		t.Errorf("user = %q", user)
	}
}

func TestByteOrderMarkIsAccepted(t *testing.T) {
	withMark := "\xef\xbb\xbf" + base
	r, err := Parse([]byte(withMark))
	if err != nil {
		t.Fatal(err)
	}
	// The SHA-256 of the three bytes of the mark followed by base, computed with sha256sum.
	if want := "dcde1b65c8e42dac4bff81132cb790fe01394e6182def7c2cb30529b6ac736a6"; r.Hash != want {
		t.Errorf("Hash = %s, want %s: the hash of the file's bytes, mark included", r.Hash, want)
	}
}

func TestParseRefuses(t *testing.T) {
	cases := []struct {
		name string
		text string
		want string
	}{
		{"an unknown field", swap(t, base, `"seed": 42,`, `"seed": 42, "colour": "red",`), `unknown field "colour"`},
		{"an unknown field in model", swap(t, base, `"id": "gpt-oss-20b",`, `"id": "gpt-oss-20b", "path": "m.gguf",`), `unknown field "path"`},
		{"an unknown field in sampling", swap(t, base, `"top_p": 0.95,`, `"top_p": 0.95, "top_k": 40,`), `unknown field "top_k"`},
		// The decoder takes each of these for the field of the same letters; only the documented spelling is one.
		{"a field in capitals beside itself", swap(t, base, `"seed": 42,`, `"seed": 42, "SEED": 43,`), `unknown field "SEED"`},
		{"a field in capitals before itself", swap(t, base, `"seed": 42,`, `"SEED": 43, "seed": 42,`), `unknown field "SEED"`},
		{"a field in capitals alone", swap(t, base, `"seed": 42,`, `"SEED": 42,`), `unknown field "SEED"`},
		{"kind with a capital", swap(t, base, `"kind": "record"`, `"Kind": "record"`), `unknown field "Kind"`},
		{"model with a capital", swap(t, base, `"model": {`, `"Model": {`), `unknown field "Model"`},
		{"per_input in another case", swap(t, base, `"per_input": 3`, `"Per_Input": 3`), `unknown field "Per_Input"`},
		{"a field of model in capitals", swap(t, base, `"id": "gpt-oss-20b"`, `"ID": "gpt-oss-20b"`), `unknown field "ID"`},
		{"a field of model in capitals beside itself", swap(t, base, `"id": "gpt-oss-20b",`, `"id": "gpt-oss-20b", "File_SHA256": "00",`), `unknown field "File_SHA256"`},
		{"a field of sampling in capitals", swap(t, base, `"max_tokens": 512`, `"MAX_TOKENS": 512`), `unknown field "MAX_TOKENS"`},
		{"a field of sampling in capitals beside itself", swap(t, base, `"max_tokens": 512`, `"max_tokens": 512, "Top_P": 0.5`), `unknown field "Top_P"`},
		{"text after the recipe", base + ` {}`, "more than one JSON value in the file"},
		{"a missing kind", swap(t, base, `"kind": "record",`, ``), "kind is missing"},
		{"an unknown kind", swap(t, base, `"kind": "record"`, `"kind": "poem"`), `unknown kind "poem"`},
		{"kind qa with the members of a record recipe", swap(t, base, `"kind": "record"`, `"kind": "qa"`), "inputs is a member of record recipes only"},
		{"a member of qa recipes", swap(t, base, `"seed": 42,`, `"seed": 42, "count": 3,`), "count is a member of qa recipes only"},
		{"a judge", swap(t, base, `"seed": 42,`, `"seed": 42, "judge": {},`), "judge is a member of qa recipes only"},
		{"a judge that is null", swap(t, base, `"seed": 42,`, `"seed": 42, "judge": null,`), "judge is a member of qa recipes only"},
		{"a bridge", swap(t, base, `"seed": 42,`, `"seed": 42, "bridge": {"endpoint": "http://127.0.0.1:8090/v1"},`), "bridge is a member of qa recipes only"},
		{"a bridge that is null", swap(t, base, `"seed": 42,`, `"seed": 42, "bridge": null,`), "bridge is a member of qa recipes only"},
		{"a corpus that is null", swap(t, base, `"seed": 42,`, `"seed": 42, "corpus": null,`), "corpus is a member of qa recipes only"},
		{"a count that is null", swap(t, base, `"seed": 42,`, `"seed": 42, "count": null,`), "count is a member of qa recipes only"},
		{"categories that are null", swap(t, base, `"seed": 42,`, `"seed": 42, "categories": null,`), "categories is a member of qa recipes only"},
		{"an unanswerable member that is null", swap(t, base, `"seed": 42,`, `"seed": 42, "unanswerable": null,`), "unanswerable is a member of qa recipes only"},
		{"an unanswerable prompt that is empty", swap(t, base, `"seed": 42,`, `"seed": 42, "unanswerable_prompt": "",`), "unanswerable_prompt is a member of qa recipes only"},
		{"a family that is no name", swap(t, base, `"id": "gpt-oss-20b",`, `"id": "gpt-oss-20b", "family": "two words",`), "model.family must be 1 to 64 letters, digits, '_' or '-'"},
		{"record as task", swap(t, base, `"kind": "record"`, `"kind": "task"`), "tasks must contain"},
		{"a missing name", swap(t, base, `"name": "postings",`, ``), "name must be 1 to 64 letters, digits, '_' or '-'"},
		{"a name with a space", swap(t, base, `"name": "postings"`, `"name": "job postings"`), "name must be 1 to 64 letters, digits, '_' or '-'"},
		{"a missing endpoint", swap(t, base, `"endpoint": "http://127.0.0.1:8081/v1",`, ``), "endpoint is missing"},
		{"a relative endpoint", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"/v1"`), "endpoint must be an absolute http or https URL"},
		{"an endpoint without a scheme", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"127.0.0.1:8081/v1"`), "endpoint must be an absolute http or https URL"},
		{"another scheme", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"file:///etc/models"`), "endpoint must be an absolute http or https URL"},
		{"an endpoint without a host", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"http:///v1"`), "endpoint must be an absolute http or https URL"},
		{"an endpoint that is a bare host", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"http://127.0.0.1:8081"`), "endpoint must include the API base path, such as /v1"},
		{"an endpoint that is a host and a slash", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"https://models.example/"`), "endpoint must include the API base path, such as /v1"},
		{"credentials in the endpoint", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"http://user:secret@127.0.0.1:8081/v1"`), "endpoint must not carry credentials, a query or a fragment"},
		{"a query in the endpoint", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"http://127.0.0.1:8081/v1?key=secret"`), "endpoint must not carry credentials, a query or a fragment"},
		{"a fragment in the endpoint", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"http://127.0.0.1:8081/v1#x"`), "endpoint must not carry credentials, a query or a fragment"},
		{"a fragment mark at the end of the endpoint", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"http://127.0.0.1:8081/v1#"`), "endpoint must not carry credentials, a query or a fragment"},
		{"a fragment mark inside the endpoint", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"http://127.0.0.1:8081/#/v1"`), "endpoint must not carry credentials, a query or a fragment"},
		{"a question mark at the end of the endpoint", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"http://127.0.0.1:8081/v1?"`), "endpoint must not carry credentials, a query or a fragment"},
		{"a question mark inside the endpoint", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"http://127.0.0.1:8081/api?/v1"`), "endpoint must not carry credentials, a query or a fragment"},
		{"an endpoint of 2049 bytes", swap(t, base, `"http://127.0.0.1:8081/v1"`, `"http://127.0.0.1:8081/v1/`+strings.Repeat("a", 2024)+`"`), "endpoint must be at most 2048 bytes"},
		{"an empty model id", swap(t, base, `"id": "gpt-oss-20b"`, `"id": ""`), "model.id is missing"},
		{"a model id of 257 bytes", swap(t, base, `"id": "gpt-oss-20b"`, `"id": "`+strings.Repeat("m", 257)+`"`), "model.id must be at most 256 bytes"},
		{"a model id of 129 characters in 258 bytes", swap(t, base, `"id": "gpt-oss-20b"`, `"id": "`+strings.Repeat("é", 129)+`"`), "model.id must be at most 256 bytes"},
		{"a missing file hash", swap(t, base, `, "file_sha256": "00000000000000000000000000000000000000000000000000000000000000AB"`, ``), "model.file_sha256 is missing"},
		{"an empty file hash", swap(t, base, `00000000000000000000000000000000000000000000000000000000000000AB`, ``), "model.file_sha256 is missing"},
		{"a file hash of 63 characters", swap(t, base, `00000000000000000000000000000000000000000000000000000000000000AB`, `0000000000000000000000000000000000000000000000000000000000000AB`), "model.file_sha256 must be 64 hex characters"},
		{"a short file hash", swap(t, base, `00000000000000000000000000000000000000000000000000000000000000AB`, `00AB`), "model.file_sha256 must be 64 hex characters"},
		{"a file hash that is not hex", swap(t, base, `00000000000000000000000000000000000000000000000000000000000000AB`, `00000000000000000000000000000000000000000000000000000000000000XY`), "model.file_sha256 must be 64 hex characters"},
		{"max_tokens zero", swap(t, base, `"max_tokens": 512`, `"max_tokens": 0`), "sampling.max_tokens must be positive"},
		{"max_tokens missing", swap(t, base, `, "max_tokens": 512`, ``), "sampling.max_tokens must be positive"},
		{"max_tokens negative", swap(t, base, `"max_tokens": 512`, `"max_tokens": -1`), "sampling.max_tokens must be positive"},
		{"a negative temperature", swap(t, base, `"temperature": 0.8`, `"temperature": -0.1`), "sampling.temperature must not be negative"},
		{"top_p zero", swap(t, base, `"top_p": 0.95`, `"top_p": 0`), "sampling.top_p must be above 0 and at most 1"},
		{"top_p above one", swap(t, base, `"top_p": 0.95`, `"top_p": 1.5`), "sampling.top_p must be above 0 and at most 1"},
		{"a negative per_input", swap(t, base, `"per_input": 3`, `"per_input": -1`), "per_input must not be negative"},
		{"too many records", swap(t, base, `"per_input": 3`, `"per_input": 50001`), "more than 100000 records in one recipe"},
		{"a per_input that would overflow", swap(t, base, `"per_input": 3`, `"per_input": 4611686018427387904`), "more than 100000 records in one recipe"},
		{"a negative seed", swap(t, base, `"seed": 42`, `"seed": -1`), "seed must be at least 0 and at most 2147483647 for the last record"},
		{"a seed the last record pushes too far", swap(t, base, `"seed": 42`, `"seed": 2147483643`), "seed must be at least 0 and at most 2147483647 for the last record"},
		{"a seed at the 64-bit limit", swap(t, base, `"seed": 42`, `"seed": 9223372036854775807`), "seed must be at least 0 and at most 2147483647 for the last record"},
		{"a missing prompt", swap(t, base, `"prompt": "Write a job posting for a {{role}} in {{ city }}.",`, ``), "prompt is missing"},
		{"a placeholder without a value", swap(t, base, `{"role": "baker", "city": "Eastmere", "style": "long"}`, `{"role": "baker", "style": "long"}`), "input 1 has no value for {{city}}"},
		{"a system placeholder without a value", swap(t, base, `"city": "Northbridge", "style": "short"`, `"city": "Northbridge"`), "input 0 has no value for {{style}}"},
		{"an input value that is not a string", swap(t, base, `"role": "welder"`, `"role": 5`), "unmarshal"},
		{"a missing schema", swap(t, swap(t, base, `"per_input": 3,`, `"per_input": 3`), `"schema": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}`, ``), "schema is missing"},
		{"a null schema", swap(t, base, `{"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}`, `null`), "schema must be a JSON object"},
		{"a schema that is a list", swap(t, base, `{"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}`, `[]`), "schema must be a JSON object"},
		{"an unsupported schema keyword", swap(t, base, `"title": {"type": "string"}`, `"title": {"type": "string", "pattern": "^[A-Z]"}`), `schema /properties/title: keyword "pattern" is not supported`},
		{"template arguments, which no recipe sets", swap(t, base, `"seed": 42,`, `"seed": 42, "chat_template_kwargs": {"enable_thinking": true},`), `unknown field "chat_template_kwargs"`},
		{"a member twice", swap(t, base, `"seed": 42,`, `"seed": 42, "seed": 43,`), "$.seed: duplicate member"},
		{"a member twice with the same value", swap(t, base, `"kind": "record",`, `"kind": "record", "kind": "record",`), "$.kind: duplicate member"},
		{"a member twice in model", swap(t, base, `"id": "gpt-oss-20b",`, `"id": "gpt-oss-20b", "id": "another",`), "$.model.id: duplicate member"},
		{"a member twice in an input", swap(t, base, `{"role": "welder",`, `{"role": "welder", "role": "fitter",`), "$.inputs[0].role: duplicate member"},
		{"a keyword twice in the schema", swap(t, base, `"title": {"type": "string"}`, `"title": {"type": "string", "type": "integer"}`), "$.schema.properties.title.type: duplicate member"},
		{"a number out of range in the schema", swap(t, base, `"title": {"type": "string"}`, `"title": {"type": "string", "minLength": 1e9999999}`), "$.schema.properties.title.minLength: number 1e9999999 is out of range"},
		{"a number out of range by its value", swap(t, base, `"title": {"type": "string"}`, `"title": {"type": "number", "maximum": 10e400}`), "$.schema.properties.title.maximum: number 10e400 is out of range"},
		// The recipe, its schema, the properties and the property are four levels; 509 arrays make 513.
		{"nesting of 513 levels", swap(t, base, `"title": {"type": "string"}`, `"title": {"const": `+strings.Repeat("[", 509)+strings.Repeat("]", 509)+`}`), "arrays and objects are nested deeper than 512 levels"},
		{"not JSON at all", `kind: record`, "invalid character"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse([]byte(tc.text))
			if err == nil {
				t.Fatalf("Parse accepted the recipe:\n%s", tc.text)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("error %q, want it to contain %q", err, tc.want)
			}
		})
	}
}

func TestAPlaceholderNeedsAnInput(t *testing.T) {
	text := `{"kind":"record","name":"n","endpoint":"http://127.0.0.1:1/v1","model":{"id":"m","file_sha256":"00000000000000000000000000000000000000000000000000000000000000ab"},"sampling":{"max_tokens":8},"prompt":"Write about {{topic}}.","schema":{}}`
	_, err := Parse([]byte(text))
	if err == nil || err.Error() != "input 0 has no value for {{topic}}" {
		t.Errorf("err = %v", err)
	}
}

func TestDeepestAndLargestValuesAreAccepted(t *testing.T) {
	// 508 arrays below the four levels of the property make 512; 10e399 is 1e400, the largest exponent.
	text := swap(t, base, `"title": {"type": "string"}`, `"title": {"const": `+strings.Repeat("[", 508)+strings.Repeat("]", 508)+`, "maximum": 10e399}`)
	if _, err := Parse([]byte(text)); err != nil {
		t.Error(err)
	}
}

func TestLongestEndpointAndModelIDAreAccepted(t *testing.T) {
	endpoint := "http://127.0.0.1:8081/v1/" + strings.Repeat("a", 2023)
	id := strings.Repeat("é", 128)
	if len(endpoint) != 2048 || len(id) != 256 {
		t.Fatalf("the test's endpoint has %d bytes and its model id %d, want 2048 and 256", len(endpoint), len(id))
	}
	text := swap(t, swap(t, base, `"http://127.0.0.1:8081/v1"`, `"`+endpoint+`"`), `"id": "gpt-oss-20b"`, `"id": "`+id+`"`)
	r, err := Parse([]byte(text))
	if err != nil {
		t.Fatal(err)
	}
	if r.Endpoint != endpoint || r.Model.ID != id {
		t.Errorf("endpoint of %d bytes, model id of %d bytes", len(r.Endpoint), len(r.Model.ID))
	}
}

func TestLoad(t *testing.T) {
	example := filepath.Join("..", "..", "examples", "postings.json")
	// As shipped the example names no model file, so it must not run: its replies would be cached under no model.
	_, err := Load(example)
	if want := "recipe " + example + ": model.file_sha256 must be 64 hex characters"; err == nil || err.Error() != want {
		t.Fatalf("the example as shipped: err = %v, want %q", err, want)
	}

	// With the placeholder replaced as the README says, it is a valid recipe.
	shipped, err := os.ReadFile(example)
	if err != nil {
		t.Fatal(err)
	}
	const digest = "9f86d081884c7d659a2feab0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
	filled := filepath.Join(t.TempDir(), "postings.json")
	if err := os.WriteFile(filled, []byte(swap(t, string(shipped), "REPLACE-WITH-THE-SHA256-OF-THE-MODEL-FILE", digest)), 0o644); err != nil {
		t.Fatal(err)
	}
	r, err := Load(filled)
	if err != nil {
		t.Fatal(err)
	}
	if r.Records() != 6 {
		t.Errorf("the example asks for %d records, want 6", r.Records())
	}
	if r.Model.FileSHA256 != digest {
		t.Errorf("the example's model file hash is %q, want %s", r.Model.FileSHA256, digest)
	}
	const pastry = `Use the exact title "Pastry Chef", city "Eastmere" and employer "Example Bakery Ltd". ` +
		`Choose an annual salary range with a positive minimum and a higher maximum. List three specific skills. ` +
		`Write only two short sentences about the work in the description, using all three skill phrases verbatim.`
	if _, user := r.Prompts(2); user != pastry {
		t.Errorf("record 2 of the example: %q", user)
	}

	missing := filepath.Join(t.TempDir(), "no such recipe.json")
	if _, err := Load(missing); err == nil || !strings.HasPrefix(err.Error(), "recipe: open "+missing+": ") {
		t.Errorf("a missing file: err = %v, want it to name the file by its path", err)
	}
	inNoFolder := filepath.Join(t.TempDir(), "no such folder", "recipe.json")
	if _, err := Load(inNoFolder); err == nil || !strings.HasPrefix(err.Error(), "recipe: open "+inNoFolder+": ") {
		t.Errorf("a file in a missing folder: err = %v, want it to name the file by its path", err)
	}
}

func TestUnreadableRecipeIsRefusedInTheWordsOfTheSystem(t *testing.T) {
	dir := t.TempDir()
	for _, path := range []string{filepath.Join(dir, "no such recipe.json"), filepath.Join(dir, "no such folder", "recipe.json"), dir, ""} {
		_, opened := os.ReadFile(path)
		if opened == nil {
			t.Fatalf("%q can be read", path)
		}
		if _, err := Load(path); err == nil || err.Error() != "recipe: "+opened.Error() {
			t.Errorf("Load(%q): err = %v, want what reading the path says: %v", path, err, opened)
		}
	}
}

func TestRecordRecipeInAFolderThatCanOnlyBeSearched(t *testing.T) {
	if runtime.GOOS == "windows" || os.Geteuid() == 0 {
		t.Skip("needs permissions that bind: not on Windows, not as root")
	}
	top := t.TempDir()
	searched, elsewhere := filepath.Join(top, "searched"), filepath.Join(top, "elsewhere")
	for dir, name := range map[string]string{searched: "searched", elsewhere: "elsewhere"} {
		if err := os.Mkdir(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "recipe.json"), []byte(swap(t, base, `"name": "postings"`, `"name": "`+name+`"`)), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	links := map[string]string{"beside.json": "recipe.json", "leaving.json": filepath.Join("..", "elsewhere", "recipe.json")}
	for link, target := range links {
		if err := os.Symlink(target, filepath.Join(searched, link)); err != nil {
			t.Fatal(err)
		}
	}
	for _, dir := range []string{searched, elsewhere} {
		if err := os.Chmod(dir, 0o111); err != nil {
			t.Fatal(err)
		}
		// Listed again, so the test's folder can be removed.
		t.Cleanup(func() { os.Chmod(dir, 0o755) })
	}
	if _, err := os.ReadDir(searched); err == nil {
		t.Skip("a folder without read permission can be listed here")
	}
	for file, want := range map[string]string{"recipe.json": "searched", "beside.json": "searched", "leaving.json": "elsewhere"} {
		path := filepath.Join(searched, file)
		if r, err := Load(path); err != nil || r.Name != want || r.Kind != "record" {
			t.Errorf("Load(%s) = %+v, %v; want the record recipe %q: its file can be read", path, r, err, want)
		}
	}
}
