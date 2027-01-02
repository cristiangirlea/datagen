package dataset

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// Stand-ins for the hashes of a corpus file and of another one.
const (
	corpusSHA      = "cc33cc33cc33cc33cc33cc33cc33cc33cc33cc33cc33cc33cc33cc33cc33cc33"
	otherCorpusSHA = "dd44dd44dd44dd44dd44dd44dd44dd44dd44dd44dd44dd44dd44dd44dd44dd44"
)

func qaManifest() Manifest {
	m := sampleManifest()
	m.Recipe.Kind = "qa"
	m.Model.Family, m.Model.FileSHA256 = "family-a", otherCorpusSHA
	m.Corpus = &CorpusInfo{SHA256: corpusSHA, Documents: 3}
	return m
}

func judgedManifest() Manifest {
	m := qaManifest()
	m.Judge = &JudgeInfo{Endpoint: "http://127.0.0.1:8082/v1", Model: ModelInfo{ID: "judge", FileSHA256: otherRecipeSHA, Family: "family-b"}, Sampling: Sampling{MaxTokens: 16}, InstructionsSHA256: corpusSHA, InputManifestSHA256: recipeSHA}
	return m
}

// publish writes a dataset of one kept line and these rejects.
func publish(t *testing.T, dir string, want Expect, m Manifest, line, rejects string) {
	t.Helper()
	d, err := OpenFor(dir, want)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	w, err := d.Create()
	if err != nil {
		t.Fatal(err)
	}
	if err := w.Keep([]byte(line)); err != nil {
		t.Fatal(err)
	}
	if err := w.CarryRejects(strings.NewReader(rejects)); err != nil {
		t.Fatal(err)
	}
	if err := w.Commit(ctx, m); err != nil {
		t.Fatal(err)
	}
}

func openFor(dir string, want Expect) error {
	d, err := OpenFor(dir, want)
	if err == nil {
		err = d.Close()
	}
	return err
}

func TestKeepAndCarryRejectsWriteTheBytesTheyAreGiven(t *testing.T) {
	dir := t.TempDir()
	// Spacing and escapes that Accept and Reject would not write this way.
	const line, rejects = `{ "index":0,  "question":"a \u003c b" }`, "{\"index\": 1}\n{ \"index\":2 }\n"
	publish(t, dir, Expect{Recipe: recipeSHA, Corpus: corpusSHA}, qaManifest(), line, rejects)
	if got := read(t, dir, "data.jsonl"); got != line+"\n" {
		t.Errorf("data.jsonl = %q, want the line as it was given", got)
	}
	if got := read(t, dir, "rejects.jsonl"); got != rejects {
		t.Errorf("rejects.jsonl = %q, want %q", got, rejects)
	}
	if got := names(t, dir); !reflect.DeepEqual(got, finalNames) {
		t.Errorf("the directory holds %v", got)
	}

	// A reject of this pass comes after the ones carried over.
	second := t.TempDir()
	d, err := OpenFor(second, Expect{Recipe: recipeSHA, Corpus: corpusSHA, Judged: true})
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	w, err := d.Create()
	if err != nil {
		t.Fatal(err)
	}
	if err := w.CarryRejects(strings.NewReader(rejects)); err != nil {
		t.Fatal(err)
	}
	if err := w.Reject(Reject{Index: 3, Filter: "judge", Reason: "r", Raw: line}); err != nil {
		t.Fatal(err)
	}
	if err := w.Commit(ctx, judgedManifest()); err != nil {
		t.Fatal(err)
	}
	if got, want := read(t, second, "rejects.jsonl"), rejects+`{"index":3,"filter":"judge","reason":"r","raw":"{ \"index\":0,  \"question\":\"a \\u003c b\" }"}`+"\n"; got != want {
		t.Errorf("rejects.jsonl = %q, want %q", got, want)
	}
}

func TestDirectoryOfAnotherCorpusOrAnotherPassIsRefused(t *testing.T) {
	const anotherCorpus = "the directory holds another dataset: manifest.json is of another corpus" + elsewhereText
	const judgedOnes = "the directory holds another dataset: manifest.json is a judged dataset's" + elsewhereText
	const generatedOnes = "the directory holds another dataset: manifest.json is a generated dataset's, not a judged one's" + elsewhereText
	const anotherJudge = "the directory holds another dataset: manifest.json is of another judge or of another input" + elsewhereText
	const otherInstructions = "the directory holds another dataset: manifest.json is of a judge with other instructions, from another version of datagen" + elsewhereText
	// byJudge is what a judge pass expects: the judge of judgedManifest and its input, with one thing changed.
	byJudge := func(edit func(*JudgeInfo)) Expect {
		judge := *judgedManifest().Judge
		edit(&judge)
		return Expect{Recipe: recipeSHA, Corpus: corpusSHA, Judged: true, Judge: &judge}
	}
	generated, judged := t.TempDir(), t.TempDir()
	publish(t, generated, Expect{Recipe: recipeSHA, Corpus: corpusSHA}, qaManifest(), `{"index":0}`, "")
	publish(t, judged, Expect{Recipe: recipeSHA, Corpus: corpusSHA, Judged: true}, judgedManifest(), `{"index":0}`, "")

	cases := []struct {
		name string
		dir  string
		want Expect
		err  string
	}{
		{"the same run again", generated, Expect{Recipe: recipeSHA, Corpus: corpusSHA}, ""},
		{"the same judge pass again", judged, Expect{Recipe: recipeSHA, Corpus: corpusSHA, Judged: true}, ""},
		{"another recipe", generated, Expect{Recipe: otherRecipeSHA, Corpus: corpusSHA}, anotherRecipes},
		{"another corpus", generated, Expect{Recipe: recipeSHA, Corpus: otherCorpusSHA}, anotherCorpus},
		{"another corpus, judged", judged, Expect{Recipe: recipeSHA, Corpus: otherCorpusSHA, Judged: true}, anotherCorpus},
		{"a run into a judged directory", judged, Expect{Recipe: recipeSHA, Corpus: corpusSHA}, judgedOnes},
		{"a judge pass into a generated directory", generated, Expect{Recipe: recipeSHA, Corpus: corpusSHA, Judged: true}, generatedOnes},
		{"the same judge pass again, by its judge and input", judged, byJudge(func(*JudgeInfo) {}), ""},
		{"another judge's endpoint", judged, byJudge(func(j *JudgeInfo) { j.Endpoint = "http://127.0.0.1:8083/v1" }), anotherJudge},
		{"another judge's model id", judged, byJudge(func(j *JudgeInfo) { j.Model.ID = "judge-2" }), anotherJudge},
		{"another judge's model file", judged, byJudge(func(j *JudgeInfo) { j.Model.FileSHA256 = corpusSHA }), anotherJudge},
		{"another judge's family", judged, byJudge(func(j *JudgeInfo) { j.Model.Family = "family-c" }), anotherJudge},
		{"another judge's sampling", judged, byJudge(func(j *JudgeInfo) { j.Sampling.MaxTokens = 17 }), anotherJudge},
		{"a judge with a temperature", judged, byJudge(func(j *JudgeInfo) { j.Sampling.Temperature = new(float64) }), anotherJudge},
		{"a judge with other instructions", judged, byJudge(func(j *JudgeInfo) { j.InstructionsSHA256 = otherCorpusSHA }), otherInstructions},
		{"another input", judged, byJudge(func(j *JudgeInfo) { j.InputManifestSHA256 = otherCorpusSHA }), anotherJudge},
		{"a judge named for a generated dataset", generated, Expect{Recipe: recipeSHA, Corpus: corpusSHA, Judge: judgedManifest().Judge}, anotherJudge},
		{"a judge pass, by its judge, into a generated directory", generated, byJudge(func(*JudgeInfo) {}), generatedOnes},
	}
	for _, tc := range cases {
		before := [3]string{read(t, tc.dir, "data.jsonl"), read(t, tc.dir, "rejects.jsonl"), read(t, tc.dir, "manifest.json")}
		err := openFor(tc.dir, tc.want)
		if (tc.err == "") != (err == nil) || (err != nil && err.Error() != tc.err) {
			t.Errorf("%s: err = %v, want %q", tc.name, err, tc.err)
		}
		if after := [3]string{read(t, tc.dir, "data.jsonl"), read(t, tc.dir, "rejects.jsonl"), read(t, tc.dir, "manifest.json")}; after != before {
			t.Errorf("%s: the dataset changed", tc.name)
		}
		if got := names(t, tc.dir); !reflect.DeepEqual(got, finalNames) {
			t.Errorf("%s: the directory holds %v", tc.name, got)
		}
	}
}

func TestManifestsOfEachKindAreRecognised(t *testing.T) {
	text := func(m Manifest) []byte {
		m.Files = Files{Data: FileInfo{SHA256: emptySHA}, Rejects: FileInfo{SHA256: emptySHA}}
		data, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	change := func(m Manifest, edit func(*Manifest)) Manifest {
		// Copies of what the edit reaches through a pointer.
		if m.Corpus != nil {
			corpus := *m.Corpus
			m.Corpus = &corpus
		}
		if m.Judge != nil {
			judge := *m.Judge
			m.Judge = &judge
		}
		if m.Bridge != nil {
			bridge := *m.Bridge
			m.Bridge = &bridge
		}
		edit(&m)
		return m
	}
	cases := []struct {
		name string
		m    Manifest
		ours bool
	}{
		{"a record dataset", sampleManifest(), true},
		{"a qa dataset", qaManifest(), true},
		{"a judged qa dataset", judgedManifest(), true},
		{"a record dataset with a corpus", change(sampleManifest(), func(m *Manifest) { m.Corpus = &CorpusInfo{SHA256: corpusSHA} }), false},
		{"a judged record dataset", change(sampleManifest(), func(m *Manifest) { m.Judge = judgedManifest().Judge }), false},
		{"a qa dataset without a corpus", change(qaManifest(), func(m *Manifest) { m.Corpus = nil }), false},
		{"a qa dataset with a corpus hash that is none", change(qaManifest(), func(m *Manifest) { m.Corpus.SHA256 = "cc33" }), false},
		{"a qa dataset with a negative number of documents", change(qaManifest(), func(m *Manifest) { m.Corpus.Documents = -1 }), false},
		{"a qa dataset without the generator's family", change(qaManifest(), func(m *Manifest) { m.Model.Family = "" }), false},
		{"a judge without an endpoint", change(judgedManifest(), func(m *Manifest) { m.Judge.Endpoint = "" }), false},
		{"a judge without a model id", change(judgedManifest(), func(m *Manifest) { m.Judge.Model.ID = "" }), false},
		{"a judge without a family", change(judgedManifest(), func(m *Manifest) { m.Judge.Model.Family = "" }), false},
		{"a judge from before the instructions were recorded", change(judgedManifest(), func(m *Manifest) { m.Judge.InstructionsSHA256 = "" }), true},
		{"a judge with an instructions hash that is none", change(judgedManifest(), func(m *Manifest) { m.Judge.InstructionsSHA256 = "cc33" }), false},
		{"a judge without the input's hash", change(judgedManifest(), func(m *Manifest) { m.Judge.InputManifestSHA256 = "" }), false},
		{"a kind of later", change(qaManifest(), func(m *Manifest) { m.Recipe.Kind = "task" }), false},
		{"a qa dataset with a bridge", change(qaManifest(), func(m *Manifest) {
			m.Bridge = &BridgeInfo{Endpoint: "http://127.0.0.1:8090/v1", RerankModel: "r", EmbedModel: "e"}
		}), true},
		{"a qa dataset with a bridge that has no model yet", change(qaManifest(), func(m *Manifest) { m.Bridge = &BridgeInfo{Endpoint: "http://127.0.0.1:8090/v1"} }), true},
		{"a judged qa dataset with a bridge", change(judgedManifest(), func(m *Manifest) { m.Bridge = &BridgeInfo{Endpoint: "http://127.0.0.1:8090/v1", RerankModel: "r"} }), true},
		{"a bridge without an endpoint", change(qaManifest(), func(m *Manifest) { m.Bridge = &BridgeInfo{RerankModel: "r"} }), false},
		{"a bridge with a model name that is too long", change(qaManifest(), func(m *Manifest) {
			m.Bridge = &BridgeInfo{Endpoint: "http://127.0.0.1:8090/v1", EmbedModel: strings.Repeat("e", 257)}
		}), false},
		{"a bridge with a model name of 129 bytes", change(qaManifest(), func(m *Manifest) {
			m.Bridge = &BridgeInfo{Endpoint: "http://127.0.0.1:8090/v1", RerankModel: strings.Repeat("r", 129)}
		}), false},
		{"a bridge with a model name that is no name", change(qaManifest(), func(m *Manifest) {
			m.Bridge = &BridgeInfo{Endpoint: "http://127.0.0.1:8090/v1", EmbedModel: "two words"}
		}), false},
		{"a bridge with a model name of the characters of names", change(qaManifest(), func(m *Manifest) {
			m.Bridge = &BridgeInfo{Endpoint: "http://127.0.0.1:8090/v1", RerankModel: "cross-encoder/ms-marco-MiniLM-L-6-v2", EmbedModel: "BAAI/bge-small-en-v1.5"}
		}), true},
		{"a record dataset with a bridge", change(sampleManifest(), func(m *Manifest) { m.Bridge = &BridgeInfo{Endpoint: "http://127.0.0.1:8090/v1"} }), false},
	}
	for _, tc := range cases {
		if _, got := ours(text(tc.m)); got != tc.ours {
			t.Errorf("%s: ours = %v, want %v", tc.name, got, tc.ours)
		}
	}
	// A record manifest is written as before: no member of the other kinds appears in it, and a qa manifest without a bridge has no member for one.
	if plain := string(text(qaManifest())); strings.Contains(plain, "bridge") {
		t.Errorf("a qa manifest without a bridge names one: %s", plain)
	}
	if record := string(text(sampleManifest())); strings.Contains(record, "corpus") || strings.Contains(record, "judge") || strings.Contains(record, "family") || strings.Contains(record, "bridge") {
		t.Errorf("a record manifest names members of a qa dataset: %s", record)
	}
}

func TestOpenInput(t *testing.T) {
	const line, rejects = `{"index":0,"question":"q"}`, `{"index":1,"filter":"schema","reason":"r","raw":"x"}` + "\n"
	generated := func(t *testing.T) string {
		dir := t.TempDir()
		publish(t, dir, Expect{Recipe: recipeSHA, Corpus: corpusSHA}, qaManifest(), line, rejects)
		return dir
	}

	dir := generated(t)
	before := names(t, dir)
	in, err := OpenInput(dir, recipeSHA)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256([]byte(read(t, dir, "manifest.json")))
	if in.ManifestSHA256 != hex.EncodeToString(sum[:]) {
		t.Errorf("ManifestSHA256 = %s, want that of manifest.json", in.ManifestSHA256)
	}
	// The bytes of the file, which are the ones the manifest read from them writes again.
	if text, err := in.Manifest.Text(); err != nil || string(text) != read(t, dir, "manifest.json") || string(in.ManifestText) != string(text) {
		t.Errorf("ManifestText = %q, the manifest's Text %q (%v); want both the bytes of manifest.json", in.ManifestText, text, err)
	}
	if in.Manifest.Recipe.Kind != "qa" || in.Manifest.Corpus.SHA256 != corpusSHA || in.Manifest.Counts.Accepted != 1 {
		t.Errorf("Manifest = %+v", in.Manifest)
	}
	// Verify left both files where a reader starts.
	if data, err := io.ReadAll(in.Data); err != nil || string(data) != line+"\n" {
		t.Errorf("Data = %q, %v", data, err)
	}
	if data, err := io.ReadAll(in.Rejects); err != nil || string(data) != rejects {
		t.Errorf("Rejects = %q, %v", data, err)
	}
	if err := in.Verify(); err != nil {
		t.Errorf("Verify after the files were read: %v", err)
	}
	in.Close()
	if got := names(t, dir); !reflect.DeepEqual(got, before) {
		t.Errorf("reading the input left %v, want %v", got, before)
	}

	const incomplete = " does not match its manifest: the dataset is incomplete or was changed after it was written"
	cases := []struct {
		name    string
		recipe  string
		prepare func(t *testing.T, dir string)
		want    string
	}{
		{"another recipe's dataset", otherRecipeSHA, func(*testing.T, string) {}, "the dataset is another recipe's: its manifest names another recipe hash"},
		{"no manifest", recipeSHA, func(t *testing.T, dir string) { remove(t, dir, "manifest.json") }, "there is no manifest.json: not a dataset directory"},
		{"another tool's manifest", recipeSHA, func(t *testing.T, dir string) {
			seed(t, dir, map[string]string{"manifest.json": `{"name":"A web app"}`})
		}, "manifest.json is not a datagen manifest"},
		{"a manifest that is a directory", recipeSHA, func(t *testing.T, dir string) {
			remove(t, dir, "manifest.json")
			if err := os.Mkdir(filepath.Join(dir, "manifest.json"), 0o755); err != nil {
				t.Fatal(err)
			}
		}, "manifest.json exists and is not a regular file"},
		{"data.jsonl with one more record", recipeSHA, func(t *testing.T, dir string) {
			seed(t, dir, map[string]string{"data.jsonl": line + "\n" + line + "\n"})
		}, "data.jsonl" + incomplete},
		{"data.jsonl with another answer", recipeSHA, func(t *testing.T, dir string) {
			seed(t, dir, map[string]string{"data.jsonl": `{"index":0,"question":"Q"}` + "\n"})
		}, "data.jsonl" + incomplete},
		{"rejects.jsonl emptied", recipeSHA, func(t *testing.T, dir string) { seed(t, dir, map[string]string{"rejects.jsonl": ""}) }, "rejects.jsonl" + incomplete},
		{"no data.jsonl", recipeSHA, func(t *testing.T, dir string) { remove(t, dir, "data.jsonl") }, "the dataset is incomplete: run its recipe again to finish it"},
		{"no rejects.jsonl", recipeSHA, func(t *testing.T, dir string) { remove(t, dir, "rejects.jsonl") }, "the dataset is incomplete: run its recipe again to finish it"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := generated(t)
			tc.prepare(t, dir)
			in, err := OpenInput(dir, tc.recipe)
			if err == nil {
				in.Close()
				t.Fatal("the directory was accepted")
			}
			if err.Error() != tc.want {
				t.Errorf("err = %v, want %q", err, tc.want)
			}
		})
	}

	t.Run("a judged dataset", func(t *testing.T) {
		dir := t.TempDir()
		publish(t, dir, Expect{Recipe: recipeSHA, Corpus: corpusSHA, Judged: true}, judgedManifest(), line, rejects)
		if _, err := OpenInput(dir, recipeSHA); err == nil || err.Error() != "the dataset is a judged one: judge the generated dataset" {
			t.Errorf("err = %v", err)
		}
	})
	t.Run("a judged dataset opened as one", func(t *testing.T) {
		dir := t.TempDir()
		publish(t, dir, Expect{Recipe: recipeSHA, Corpus: corpusSHA, Judged: true}, judgedManifest(), line, rejects)
		in, err := OpenJudged(dir, recipeSHA, recipeSHA, corpusSHA)
		if err != nil {
			t.Fatal(err)
		}
		defer in.Close()
		if in.Manifest.Judge == nil || in.Manifest.Judge.InputManifestSHA256 != recipeSHA {
			t.Errorf("manifest %+v", in.Manifest)
		}
	})
	for _, tc := range []struct {
		name, recipe, input, want string
		judged                    bool
	}{
		{"a generated dataset as a judged one", recipeSHA, recipeSHA, "the dataset is a generated one, not a judged one", false},
		{"a judged dataset of another input", recipeSHA, otherRecipeSHA, "the judged dataset is of another input: its manifest names another input manifest", true},
		{"a judged dataset of another recipe", otherRecipeSHA, recipeSHA, "the dataset is another recipe's: its manifest names another recipe hash", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if tc.judged {
				publish(t, dir, Expect{Recipe: recipeSHA, Corpus: corpusSHA, Judged: true}, judgedManifest(), line, rejects)
			} else {
				publish(t, dir, Expect{Recipe: recipeSHA, Corpus: corpusSHA}, qaManifest(), line, rejects)
			}
			in, err := OpenJudged(dir, tc.recipe, tc.input, corpusSHA)
			if err == nil {
				in.Close()
				t.Fatal("the directory was accepted")
			}
			if err.Error() != tc.want {
				t.Errorf("err = %v, want %q", err, tc.want)
			}
		})
	}
	t.Run("a directory that is not there", func(t *testing.T) {
		missing := filepath.Join(t.TempDir(), "missing")
		if _, err := OpenInput(missing, recipeSHA); err == nil {
			t.Error("no error")
		}
		if _, err := os.Stat(missing); !os.IsNotExist(err) {
			t.Error("the input directory was created")
		}
	})
}

func TestOpenCompleteTakesADatasetOfAnyRecipeAsItWasWritten(t *testing.T) {
	const line = `{"index":0,"question":"q"}`
	for name, m := range map[string]Manifest{"generated": qaManifest(), "judged": judgedManifest()} {
		dir := t.TempDir()
		publish(t, dir, Expect{Recipe: recipeSHA, Corpus: corpusSHA, Judged: m.Judge != nil}, m, line, "")
		in, err := OpenComplete(dir)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		in.Close()
		if got := names(t, dir); !reflect.DeepEqual(got, finalNames) {
			t.Errorf("%s: reading it left %v", name, got)
		}

		// The same values in other bytes.
		seed(t, dir, map[string]string{"manifest.json": read(t, dir, "manifest.json") + "\n"})
		if in, err := OpenComplete(dir); err == nil {
			in.Close()
			t.Errorf("%s: a manifest with other spacing was accepted", name)
		} else if want := "manifest.json is not, byte for byte, as this tool writes it: it was changed after it was written"; err.Error() != want {
			t.Errorf("%s: err = %v, want %q", name, err, want)
		}
	}
}

func TestOpenCompleteRefusesAModelHashNoRecipeCanHave(t *testing.T) {
	for _, hash := range []string{"", "invalid", strings.Repeat("a", 62), strings.Repeat("a", 66), strings.Repeat("g", 64)} {
		for what, m := range map[string]Manifest{"model": qaManifest(), "judge's model": judgedManifest()} {
			if what == "model" {
				m.Model.FileSHA256 = hash
			} else {
				judge := *m.Judge
				judge.Model.FileSHA256 = hash
				m.Judge = &judge
			}
			dir := t.TempDir()
			publish(t, dir, Expect{Recipe: recipeSHA, Corpus: corpusSHA, Judged: m.Judge != nil}, m, `{"index":0}`, "")
			in, err := OpenComplete(dir)
			if err == nil {
				in.Close()
			}
			if want := "manifest.json: the " + what + " has no valid file_sha256"; err == nil || err.Error() != want {
				t.Errorf("%s with %q: err = %v, want %q", what, hash, err, want)
			}
		}
	}
}

func TestJudgeInstructionsDecideForOpenJudgedOnly(t *testing.T) {
	const line = `{"index":0,"question":"q"}`
	dir := t.TempDir()
	publish(t, dir, Expect{Recipe: recipeSHA, Corpus: corpusSHA, Judged: true}, judgedManifest(), line, "")
	if in, err := OpenJudged(dir, recipeSHA, recipeSHA, otherCorpusSHA); err == nil {
		in.Close()
		t.Error("OpenJudged accepted a judge with other instructions")
	} else if want := "the judge had other instructions, from another version of datagen: judge the input again into a new directory"; err.Error() != want {
		t.Errorf("OpenJudged: err = %v, want %q", err, want)
	}
	in, err := OpenComplete(dir)
	if err != nil {
		t.Fatal(err)
	}
	in.Close()
	if in.Manifest.Judge.InstructionsSHA256 != corpusSHA {
		t.Errorf("OpenComplete read the instructions hash %q", in.Manifest.Judge.InstructionsSHA256)
	}

	// As a version before the member wrote it: whole, not changed later, and the error says so.
	const member = "    \"instructions_sha256\": \"" + corpusSHA + "\",\n"
	text := read(t, dir, "manifest.json")
	if strings.Count(text, member) != 1 {
		t.Fatalf("the manifest has no one line %q:\n%s", member, text)
	}
	seed(t, dir, map[string]string{"manifest.json": strings.Replace(text, member, "", 1)})
	if in, err := OpenComplete(dir); err == nil {
		in.Close()
		t.Error("OpenComplete accepted a judge whose instructions are not recorded")
	} else if want := "the judge's instructions are not recorded, as in earlier versions of datagen: judge the input again into a new directory"; err.Error() != want {
		t.Errorf("OpenComplete: err = %v, want %q", err, want)
	}
}

func TestCheckedReaderVouchesOnlyForTheBytesItGave(t *testing.T) {
	const line, rejects = `{"index":0,"question":"q"}`, `{"index":1,"filter":"schema","reason":"r","raw":"x"}` + "\n"
	const changed = " does not match its manifest: the dataset is incomplete or was changed after it was written"
	dir := t.TempDir()
	publish(t, dir, Expect{Recipe: recipeSHA, Corpus: corpusSHA}, qaManifest(), line, rejects)
	in, err := OpenInput(dir, recipeSHA)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	for name, want := range map[string]string{DataFile: line + "\n", RejectsFile: rejects} {
		// Twice: each reader starts at the first byte.
		for range 2 {
			r, matches := in.Checked(name)
			if data, err := io.ReadAll(r); err != nil || string(data) != want {
				t.Errorf("%s: read %q, %v", name, data, err)
			}
			if err := matches(); err != nil {
				t.Errorf("%s read to its end: %v", name, err)
			}
		}
		// Not read to its end: nothing is known of the rest.
		r, matches := in.Checked(name)
		if _, err := io.ReadFull(r, make([]byte, 5)); err != nil {
			t.Fatal(err)
		}
		if err := matches(); err == nil || err.Error() != name+changed {
			t.Errorf("%s read in part: err = %v", name, err)
		}
	}

	// The file changes after the directory was opened and checked: the reader gives the new bytes and does not vouch for them.
	seed(t, dir, map[string]string{"data.jsonl": `{"index":0,"question":"Q"}` + "\n"})
	r, matches := in.Checked(DataFile)
	data, err := io.ReadAll(r)
	if err != nil || string(data) != `{"index":0,"question":"Q"}`+"\n" {
		t.Fatalf("after the change: read %q, %v", data, err)
	}
	if err := matches(); err == nil || err.Error() != "data.jsonl"+changed {
		t.Errorf("after the change: err = %v", err)
	}
	// Restored, the same open file is the manifest's again.
	seed(t, dir, map[string]string{"data.jsonl": line + "\n"})
	r, matches = in.Checked(DataFile)
	if _, err := io.Copy(io.Discard, r); err != nil || matches() != nil {
		t.Errorf("after the file was restored: %v, %v", err, matches())
	}
}

func TestParseReject(t *testing.T) {
	// What Reject writes is read back, whatever the model's text holds.
	rejects := []Reject{
		{Index: 0, Filter: "complete", Reason: "content is empty", Raw: ""},
		{Index: 3, Filter: "schema", Reason: `$: required: property "title" is missing`, Raw: "{\"a\": \"<b> & c\"}\n"},
		{Index: 99999, Filter: "judge", Reason: "r", Raw: "tab\there, a line end\xe2\x80\xa8, a zero \x00, é, a backslash \\ and \xef\xbf\xbd"},
		// A reject of the judge has its replies after the record's line, an empty one too.
		{Index: 100000, Filter: "judge", Reason: "r", Raw: "{}", JudgeReplies: []string{`{"answers":false,"note":"<n>"}`, ""}},
	}
	dir := t.TempDir()
	d, err := Open(dir, recipeSHA)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	w, err := d.Create()
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range rejects {
		if err := w.Reject(r); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Commit(ctx, sampleManifest()); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSuffix(read(t, dir, "rejects.jsonl"), "\n"), "\n")
	if len(lines) != len(rejects) {
		t.Fatalf("%d lines for %d rejects", len(lines), len(rejects))
	}
	for i, line := range lines {
		if got, ok := ParseReject([]byte(line)); !ok || !reflect.DeepEqual(got, rejects[i]) {
			t.Errorf("line %d: %+v, %v; want %+v", i, got, ok, rejects[i])
		}
	}

	const written = `{"index":3,"filter":"schema","reason":"r","raw":"x"}`
	if got, ok := ParseReject([]byte(written)); !ok || !reflect.DeepEqual(got, Reject{Index: 3, Filter: "schema", Reason: "r", Raw: "x"}) {
		t.Fatalf("ParseReject(%s) = %+v, %v", written, got, ok)
	}
	// Without replies the member is not written: a reject of a run is the four members it always was.
	if want := `{"index":0,"filter":"complete","reason":"content is empty","raw":""}`; lines[0] != want {
		t.Errorf("a reject without judge replies is %s, want %s", lines[0], want)
	}
	if want := `{"index":100000,"filter":"judge","reason":"r","raw":"{}","judge_replies":["{\"answers\":false,\"note\":\"<n>\"}",""]}`; lines[3] != want {
		t.Errorf("a reject with judge replies is %s, want %s", lines[3], want)
	}
	for name, line := range map[string]string{
		"nothing":                         ``,
		"no object":                       `[3,"schema","r","x"]`,
		"null":                            `null`,
		"without its raw text":            `{"index":3,"filter":"schema","reason":"r"}`,
		"without its index":               `{"filter":"schema","reason":"r","raw":"x"}`,
		"one more member":                 `{"index":3,"filter":"schema","reason":"r","raw":"x","note":"n"}`,
		"a member twice":                  `{"index":3,"filter":"schema","reason":"r","raw":"y","raw":"x"}`,
		"a member in capitals":            `{"Index":3,"filter":"schema","reason":"r","raw":"x"}`,
		"another order":                   `{"filter":"schema","index":3,"reason":"r","raw":"x"}`,
		"an index that is no integer":     `{"index":3.0,"filter":"schema","reason":"r","raw":"x"}`,
		"an index as text":                `{"index":"3","filter":"schema","reason":"r","raw":"x"}`,
		"a filter that is null":           `{"index":3,"filter":null,"reason":"r","raw":"x"}`,
		"spacing":                         `{"index": 3,"filter":"schema","reason":"r","raw":"x"}`,
		"a space after it":                written + " ",
		"a carriage return after it":      written + "\r",
		"an escape Reject does not write": `{"index":3,"filter":"schema","reason":"r","raw":"a\/b"}`,
		"two rejects":                     written + written,
		"no judge replies, as a list":     `{"index":3,"filter":"schema","reason":"r","raw":"x","judge_replies":[]}`,
		"no judge replies, as null":       `{"index":3,"filter":"schema","reason":"r","raw":"x","judge_replies":null}`,
		"judge replies before the raw":    `{"index":3,"filter":"schema","reason":"r","judge_replies":["y"],"raw":"x"}`,
		"a judge reply that is no text":   `{"index":3,"filter":"schema","reason":"r","raw":"x","judge_replies":[true]}`,
	} {
		if got, ok := ParseReject([]byte(line)); ok {
			t.Errorf("%s: %s was read as the reject %+v", name, line, got)
		}
	}
}

func remove(t *testing.T, dir, name string) {
	t.Helper()
	if err := os.Remove(filepath.Join(dir, name)); err != nil {
		t.Fatal(err)
	}
}

type cancelAfterRead struct {
	cancel context.CancelFunc
	reads  int
}

func (r *cancelAfterRead) Read(p []byte) (int, error) {
	r.reads++
	p[0] = 1
	r.cancel()
	return 1, nil
}

func TestContextReaderCancelsBetweenReads(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	r := &cancelAfterRead{cancel: cancel}
	n, err := io.Copy(io.Discard, contextReader{ctx: ctx, r: r})
	if n != 1 || !errors.Is(err, context.Canceled) || r.reads != 1 {
		t.Fatalf("n=%d err=%v reads=%d", n, err, r.reads)
	}
}
