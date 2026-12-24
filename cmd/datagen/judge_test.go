package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// consoleMarker is in every document of the command tests, and so in every quote; no output of the command may hold it.
const consoleMarker = "PUFFIN-MARKER-3306"

const qaCorpus = `{"id":"door","text":"The red door opens at nine. ` + consoleMarker + `"}
{"id":"lamp","text":"The lamp is lit before sunset. ` + consoleMarker + `"}
{"id":"boat","text":"The boat lands on Tuesdays. ` + consoleMarker + `"}
`

// qaServer plays both models of a qa recipe. The generator quotes the marker and asks "QUESTION <seed>?"; the judge supports no answer and finds no document that answers.
type qaServer struct {
	*httptest.Server
	generated, judged atomic.Int64
	mu                sync.Mutex
	// echo makes the server refuse every request with the prompt in its error.
	echo bool
	// invent makes the generator quote words that are in no document.
	invent bool
	// faults makes one of the two models ("generator", "judge") put the sentinel into what it sends.
	faults map[string]string
}

// sentinel stands for text that only the endpoint chose; like a document's text, the command must show it nowhere.
const sentinel = "GANNET-SENTINEL-9042"

// What an endpoint can do to get its own text into an error or a reason.
const (
	faultStatusLine       = "a status line that is none"
	faultTransferEncoding = "a transfer encoding the client does not know"
	faultMember           = "a member the schema does not have"
	faultMemberTwice      = "a member twice"
	faultFinishReason     = "a finish reason of its own"
)

// sendRaw answers with these bytes, whatever they are, and closes the connection.
func sendRaw(w http.ResponseWriter, response string) {
	conn, _, err := w.(http.Hijacker).Hijack()
	if err != nil {
		return
	}
	io.WriteString(conn, response)
	conn.Close()
}

func newQAServer(t *testing.T) *qaServer {
	t.Helper()
	s := &qaServer{}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var request struct {
			Seed           int `json:"seed"`
			ResponseFormat struct {
				JSONSchema struct {
					Name   string          `json:"name"`
					Schema json.RawMessage `json:"schema"`
				} `json:"json_schema"`
			} `json:"response_format"`
		}
		json.Unmarshal(body, &request)
		role := "generator"
		if request.ResponseFormat.JSONSchema.Name == "verdict" {
			role = "judge"
		}
		s.mu.Lock()
		echo, quote, fault := s.echo, consoleMarker, s.faults[role]
		if s.invent {
			quote = consoleMarker + " and words of the model's own"
		}
		s.mu.Unlock()
		if echo {
			w.WriteHeader(http.StatusBadRequest)
			w.Write(body)
			return
		}
		schema := string(request.ResponseFormat.JSONSchema.Schema)
		question := "QUESTION " + strconv.Itoa(request.Seed) + "?"
		var content string
		switch {
		case request.ResponseFormat.JSONSchema.Name == "verdict" && strings.Contains(schema, "supported"):
			s.judged.Add(1)
			content = `{"reason":"r","supported":false}`
		case request.ResponseFormat.JSONSchema.Name == "verdict":
			s.judged.Add(1)
			content = `{"reason":"r","answers":false}`
		case strings.Contains(schema, `"answer"`):
			s.generated.Add(1)
			content = `{"question":"` + question + `","answer":"ANSWER","quote":"` + quote + `"}`
		default:
			s.generated.Add(1)
			content = `{"question":"` + question + `"}`
		}
		finish := "stop"
		switch fault {
		case faultStatusLine:
			sendRaw(w, sentinel+"\r\n\r\n")
			return
		case faultTransferEncoding:
			sendRaw(w, "HTTP/1.1 200 OK\r\nTransfer-Encoding: "+sentinel+"\r\n\r\n")
			return
		case faultMember:
			content = strings.TrimSuffix(content, "}") + `,"` + sentinel + `":1}`
		case faultMemberTwice:
			content = `{"` + sentinel + `":1,"` + sentinel + `":2}`
		case faultFinishReason:
			finish = sentinel
		}
		json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{"message": map[string]any{"content": content}, "finish_reason": finish}},
		})
	}))
	t.Cleanup(s.Close)
	return s
}

func (s *qaServer) setEcho(echo bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.echo = echo
}

func (s *qaServer) setFault(role, fault string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.faults = map[string]string{role: fault}
}

func (s *qaServer) setInvent(invent bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.invent = invent
}

// writeQARecipe writes a recipe of four records, two of them unanswerable over two documents, and its corpus beside it.
func writeQARecipe(t *testing.T, dir, endpoint string) string {
	t.Helper()
	text := `{
  "kind": "qa",
  "name": "handbook",
  "endpoint": "` + endpoint + `/v1",
  "model": {"id": "generator", "file_sha256": "00000000000000000000000000000000000000000000000000000000000000aa", "family": "family-a"},
  "sampling": {"max_tokens": 64},
  "seed": 10,
  "corpus": "corpus.jsonl",
  "count": 4,
  "unanswerable": {"share": 0.5, "documents": 2},
  "prompt": "{{document}}\nAsk a question.",
  "unanswerable_prompt": "{{document}}\nAsk what none of them answers.",
  "judge": {
    "endpoint": "` + endpoint + `/v1",
    "model": {"id": "judge", "file_sha256": "00000000000000000000000000000000000000000000000000000000000000bb", "family": "family-b"},
    "sampling": {"max_tokens": 256}
  }
}`
	recipe := filepath.Join(dir, "handbook.json")
	for path, content := range map[string]string{recipe: text, filepath.Join(dir, "corpus.jsonl"): qaCorpus} {
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return recipe
}

func TestMalformedQARecipeBehindALinkAsksNoModel(t *testing.T) {
	srv, count := modelServer(t)
	dir := t.TempDir()
	folder, outside := filepath.Join(dir, "recipes"), filepath.Join(dir, "outside")
	for _, each := range []string{folder, outside} {
		if err := os.Mkdir(each, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	// The file the link leads to would be a qa recipe but for one member, named by the sentinel.
	target := writeQARecipe(t, outside, srv.URL)
	text, err := os.ReadFile(target)
	if err != nil {
		t.Fatal(err)
	}
	malformed := strings.Replace(string(text), `"seed": 10,`, `"seed": 10, "`+sentinel+`": 1,`, 1)
	if malformed == string(text) {
		t.Fatal("the recipe was not changed")
	}
	if err := os.WriteFile(target, []byte(malformed), 0o644); err != nil {
		t.Fatal(err)
	}
	recipe := filepath.Join(folder, "handbook.json")
	if err := os.Symlink(target, recipe); err != nil {
		t.Skipf("no link can be created here: %v", err)
	}
	// The error may name the member: it is in the file the person named.
	code, _, stderr := invoke("run", recipe, "-o", filepath.Join(dir, "out"), "--cache", filepath.Join(dir, "cache"))
	if code != 1 {
		t.Errorf("exit %d, stderr %q; want exit 1, as for any recipe that cannot be run", code, stderr)
	}
	if count.Load() != 0 {
		t.Errorf("%d requests reached the model for a recipe that was refused", count.Load())
	}
}

// silent fails the test when what the command printed holds a document's, a question's or an answer's text.
func silent(t *testing.T, what string, printed ...string) {
	t.Helper()
	for _, text := range printed {
		for _, secret := range []string{consoleMarker, "QUESTION", "ANSWER", "red door", "lamp is lit", "boat lands"} {
			if strings.Contains(text, secret) {
				t.Errorf("%s: the command printed %q, text that must stay in the data files: %q", what, secret, text)
			}
		}
	}
}

func TestJudgeArgumentErrors(t *testing.T) {
	cases := []struct {
		name       string
		args       []string
		wantStderr string
	}{
		{"no recipe", []string{"judge"}, "datagen: expected one recipe file\n" + usageLine},
		{"no recipe but flags", []string{"judge", "--in", "in", "-o", "out"}, "datagen: expected one recipe file\n" + usageLine},
		{"two recipes", []string{"judge", "a.json", "b.json", "--in", "in", "-o", "out"}, "datagen: expected one recipe file\n" + usageLine},
		{"no output directory", []string{"judge", "a.json", "--in", "in"}, "datagen: -o <dir> is required\n" + usageLine},
		{"no input directory", []string{"judge", "a.json", "-o", "out"}, "datagen: --in <dir> is required\n" + usageLine},
		{"an empty input directory", []string{"judge", "a.json", "-o", "out", "--in", ""}, "datagen: --in <dir> is required\n" + usageLine},
		{"--in without a value", []string{"judge", "a.json", "-o", "out", "--in"}, "datagen: flag needs an argument: -in\n" + usageLine},
		{"parallel zero", []string{"judge", "a.json", "--in", "in", "-o", "out", "--parallel", "0"}, "datagen: --parallel must be at least 1\n" + usageLine},
		{"an empty cache directory", []string{"judge", "a.json", "--in", "in", "-o", "out", "--cache", ""}, "datagen: --cache must not be empty\n" + usageLine},
		{"an unknown flag", []string{"judge", "a.json", "--in", "in", "-o", "out", "--judge-rubric", "x"}, "datagen: flag provided but not defined: -judge-rubric\n" + usageLine},
		{"a flag of the judge without a value", []string{"judge", "a.json", "--in", "in", "-o", "out", "--judge-model"}, "datagen: flag needs an argument: -judge-model\n" + usageLine},
		{"a flag of judge given to run", []string{"run", "a.json", "-o", "out", "--in", "in"}, "datagen: flag provided but not defined: -in\n" + usageLine},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			code, stdout, stderr := invoke(tc.args...)
			if code != 2 || stdout != "" || stderr != tc.wantStderr {
				t.Errorf("exit %d, stdout %q, stderr %q; want exit 2 and stderr %q", code, stdout, stderr, tc.wantStderr)
			}
		})
	}
	for _, args := range [][]string{{"judge", "-h"}, {"judge", "--help"}, {"judge", "a.json", "--help"}} {
		code, stdout, stderr := invoke(args...)
		if code != 0 || stdout != usageLine || stderr != "" {
			t.Errorf("%v: exit %d, stdout %q, stderr %q", args, code, stdout, stderr)
		}
	}
}

func TestRunAndJudgeAQARecipe(t *testing.T) {
	srv := newQAServer(t)
	dir := t.TempDir()
	recipe := writeQARecipe(t, dir, srv.URL)
	out, judged, cache := filepath.Join(dir, "out dir"), filepath.Join(dir, "judged dir"), filepath.Join(dir, "cache dir")

	code, stdout, stderr := invoke("run", recipe, "-o", out, "--cache", cache)
	if code != 0 || stderr != "" || stdout != "4 records, 4 accepted, 0 rejected, 4 model calls, 0 cache hits\n" {
		t.Fatalf("run: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	silent(t, "run", stdout, stderr)

	// Flags may come before the recipe, as for run. Two answerable records, one verdict each; two unanswerable ones, a verdict for each of their two documents.
	code, stdout, stderr = invoke("judge", "--in", out, "-o", judged, "--cache", cache, "--parallel", "2", recipe)
	if code != 0 || stderr != "" || stdout != "4 records judged, 2 kept, 2 rejected, 6 model calls, 0 cache hits\n" {
		t.Fatalf("judge: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	silent(t, "judge", stdout, stderr)
	if srv.generated.Load() != 4 || srv.judged.Load() != 6 {
		t.Errorf("%d generation and %d judge requests, want 4 and 6", srv.generated.Load(), srv.judged.Load())
	}
	read := func(dir, name string) string {
		t.Helper()
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		return string(data)
	}
	// The judged directory is a dataset directory of its own: the kept lines as they were, the judge's rejects, a manifest that names both models.
	data, rejects, manifest := read(judged, "data.jsonl"), read(judged, "rejects.jsonl"), read(judged, "manifest.json")
	if strings.Count(data, "\n") != 2 || strings.Count(data, `"answerable":false`) != 2 {
		t.Errorf("judged data.jsonl = %q, want the two unanswerable records", data)
	}
	for line := range strings.SplitSeq(strings.TrimSuffix(data, "\n"), "\n") {
		if !strings.Contains(read(out, "data.jsonl"), line+"\n") {
			t.Errorf("the judged line %q is not a line of the input", line)
		}
	}
	if strings.Count(rejects, "\n") != 2 || strings.Count(rejects, `"filter":"judge","reason":"the judge does not find the answer supported by document `) != 2 {
		t.Errorf("judged rejects.jsonl = %q", rejects)
	}
	for _, want := range []string{`"id": "generator"`, `"family": "family-a"`, `"id": "judge"`, `"family": "family-b"`, `"input_manifest_sha256": "`, `"name": "judge"`, `"accepted": 2`, `"rejected": 2`} {
		if !strings.Contains(manifest, want) {
			t.Errorf("judged manifest.json lacks %s:\n%s", want, manifest)
		}
	}

	// A second pass asks for nothing and leaves the same bytes; so does one into another directory.
	for _, into := range []string{judged, filepath.Join(dir, "judged again")} {
		code, stdout, stderr = invoke("judge", recipe, "--in", out, "-o", into, "--cache", cache)
		if code != 0 || stderr != "" || stdout != "4 records judged, 2 kept, 2 rejected, 0 model calls, 6 cache hits\n" {
			t.Errorf("judge again into %s: exit %d, stdout %q, stderr %q", filepath.Base(into), code, stdout, stderr)
		}
		if read(into, "data.jsonl") != data || read(into, "rejects.jsonl") != rejects || read(into, "manifest.json") != manifest {
			t.Errorf("judge again into %s: other bytes", filepath.Base(into))
		}
	}
	if srv.judged.Load() != 6 {
		t.Errorf("%d judge requests in the end, want 6", srv.judged.Load())
	}

	// The flags replace the recipe's judge: another endpoint, model and family.
	other := newQAServer(t)
	byFlags := filepath.Join(dir, "judged by flags")
	code, stdout, stderr = invoke("judge", recipe, "--in", out, "-o", byFlags, "--cache", cache,
		"--judge-endpoint", other.URL+"/v1", "--judge-model", "other-judge", "--judge-family", "family-c",
		"--judge-file-sha256", "00000000000000000000000000000000000000000000000000000000000000CC")
	if code != 0 || stderr != "" || stdout != "4 records judged, 2 kept, 2 rejected, 6 model calls, 0 cache hits\n" {
		t.Fatalf("judge with flags: exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	if other.judged.Load() != 6 || srv.judged.Load() != 6 {
		t.Errorf("%d requests at the flag's endpoint and %d at the recipe's, want 6 and the 6 from before", other.judged.Load(), srv.judged.Load())
	}
	flagged := read(byFlags, "manifest.json")
	for _, want := range []string{`"endpoint": "` + other.URL + `/v1"`, `"id": "other-judge"`, `"family": "family-c"`, `"file_sha256": "00000000000000000000000000000000000000000000000000000000000000cc"`} {
		if !strings.Contains(flagged, want) {
			t.Errorf("the manifest of the pass with flags lacks %s:\n%s", want, flagged)
		}
	}
}

func TestQAFailuresAreOneLineWithoutTheDocuments(t *testing.T) {
	srv := newQAServer(t)
	dir := t.TempDir()
	recipe := writeQARecipe(t, dir, srv.URL)
	out, judged, cache := filepath.Join(dir, "out"), filepath.Join(dir, "judged"), filepath.Join(dir, "cache")
	failed := func(what, wantPrefix string, args ...string) {
		t.Helper()
		code, stdout, stderr := invoke(args...)
		if code != 1 || stdout != "" || !strings.HasPrefix(stderr, "datagen: "+wantPrefix) || strings.Count(stderr, "\n") != 1 {
			t.Errorf("%s: exit %d, stdout %q, stderr %q; want exit 1 and one line that starts with %q", what, code, stdout, stderr, "datagen: "+wantPrefix)
		}
		silent(t, what, stdout, stderr)
	}
	corpus := filepath.Join(dir, "corpus.jsonl")

	// A corpus line that is no document: its text is not shown.
	if err := os.WriteFile(corpus, []byte(qaCorpus+`{"id":"broken","text":"`+consoleMarker+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	failed("a bad corpus line", "recipe "+recipe+": corpus corpus.jsonl: line 4 is not one JSON object", "run", recipe, "-o", out, "--cache", cache)
	if err := os.WriteFile(corpus, []byte(qaCorpus), 0o644); err != nil {
		t.Fatal(err)
	}

	// An endpoint that answers with the prompt it was sent.
	srv.setEcho(true)
	failed("an endpoint error on run", "record 0: POST "+srv.URL+"/v1/chat/completions: HTTP 400\n", "run", recipe, "-o", out, "--cache", cache, "--parallel", "1")
	srv.setEcho(false)
	if code, _, stderr := invoke("run", recipe, "-o", out, "--cache", cache); code != 0 {
		t.Fatalf("run: exit %d, stderr %q", code, stderr)
	}
	srv.setEcho(true)
	failed("an endpoint error on judge", "record ", "judge", recipe, "--in", out, "-o", judged, "--cache", cache, "--parallel", "1")
	srv.setEcho(false)

	// Refusals of the judge pass, before any request.
	requests := srv.judged.Load()
	failed("a judge of the generator's family", `judge: the judge is of the generator's family "family-a"; it must be of another one`+"\n",
		"judge", recipe, "--in", out, "-o", judged, "--cache", cache, "--judge-family", "family-a")
	failed("a judge with the generator's model id", `judge: the judge has the generator's model id "generator"; it must be another model`+"\n",
		"judge", recipe, "--in", out, "-o", judged, "--cache", cache, "--judge-model", "generator")
	failed("a judge with the generator's model file", "judge: the judge has the generator's model file hash; it must be another model\n",
		"judge", recipe, "--in", out, "-o", judged, "--cache", cache, "--judge-file-sha256", "00000000000000000000000000000000000000000000000000000000000000AA")
	failed("the input directory as output", "output directory: it is the input directory", "judge", recipe, "--in", out, "-o", out, "--cache", cache)
	failed("no input directory", "input directory: ", "judge", recipe, "--in", filepath.Join(dir, "missing"), "-o", judged, "--cache", cache)

	// A changed input: an answer edited after the run.
	data := filepath.Join(out, "data.jsonl")
	original, err := os.ReadFile(data)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(data, []byte(strings.Replace(string(original), "ANSWER", "ANOTHER ANSWER", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	failed("a changed input", "input directory: data.jsonl does not match its manifest", "judge", recipe, "--in", out, "-o", judged, "--cache", cache)
	if srv.judged.Load() != requests {
		t.Errorf("%d judge requests for passes that were refused", srv.judged.Load()-requests)
	}
	if entries, _ := os.ReadDir(judged); len(entries) != 0 {
		t.Errorf("the refused passes left %d entries in the output directory", len(entries))
	}
}

func TestRejectedQARecordsAreCountedNotShown(t *testing.T) {
	srv := newQAServer(t)
	srv.setInvent(true)
	dir := t.TempDir()
	recipe := writeQARecipe(t, dir, srv.URL)
	out := filepath.Join(dir, "out")
	// A rejected record is a result, not a failure: the two answerable records quote what their document does not say.
	code, stdout, stderr := invoke("run", recipe, "-o", out, "--cache", filepath.Join(dir, "cache"))
	if code != 0 || stderr != "" || stdout != "4 records, 2 accepted, 2 rejected, 4 model calls, 0 cache hits\n" {
		t.Fatalf("exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	silent(t, "a run with ungrounded quotes", stdout, stderr)
	rejects, err := os.ReadFile(filepath.Join(out, "rejects.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	// The reason names the document; the quote itself is in the reject's raw text and nowhere else.
	if strings.Count(string(rejects), `"filter":"grounded","reason":"the quote is not in document \"`) != 2 || strings.Count(string(rejects), consoleMarker) != 2 {
		t.Errorf("rejects.jsonl = %s", rejects)
	}
}

func TestNothingTheEndpointSendsReachesTheConsoleOrAReason(t *testing.T) {
	type reject struct {
		Index  int    `json:"index"`
		Filter string `json:"filter"`
		Reason string `json:"reason"`
		Raw    string `json:"raw"`
		// JudgeReplies is absent from a reject of the run.
		JudgeReplies []string `json:"judge_replies"`
	}
	// rejectsOf reads rejects.jsonl member by member: a reason is looked at apart from the raw text beside it.
	rejectsOf := func(t *testing.T, dir string) []reject {
		t.Helper()
		data, err := os.ReadFile(filepath.Join(dir, "rejects.jsonl"))
		if err != nil {
			t.Fatal(err)
		}
		var all []reject
		for line := range strings.SplitSeq(strings.TrimSuffix(string(data), "\n"), "\n") {
			var r reject
			if err := json.Unmarshal([]byte(line), &r); err != nil {
				t.Fatalf("rejects.jsonl line %q: %v", line, err)
			}
			all = append(all, r)
		}
		return all
	}
	absent := func(t *testing.T, what string, texts ...string) {
		t.Helper()
		for _, text := range texts {
			if strings.Contains(text, sentinel) {
				t.Errorf("%s holds the endpoint's own text: %q", what, text)
			}
		}
	}
	faults := []struct {
		name string
		// reason is what a reject says of the reply; empty where the call itself fails.
		reason string
		// inRaw is set where the generator's reply, kept as raw, holds the sentinel.
		inRaw bool
	}{
		{faultStatusLine, "", false},
		{faultTransferEncoding, "", false},
		{faultMember, "content does not fit the schema", true},
		{faultMemberTwice, "content has a member twice", true},
		{faultFinishReason, `finish_reason is not "stop"`, false},
	}
	for _, fault := range faults {
		t.Run("run: "+fault.name, func(t *testing.T) {
			srv := newQAServer(t)
			dir := t.TempDir()
			recipe := writeQARecipe(t, dir, srv.URL)
			out := filepath.Join(dir, "out")
			srv.setFault("generator", fault.name)
			code, stdout, stderr := invoke("run", recipe, "-o", out, "--cache", filepath.Join(dir, "cache"), "--parallel", "1")
			absent(t, "the console", stdout, stderr)
			silent(t, fault.name, stdout, stderr)
			if fault.reason == "" {
				if want := "datagen: record 0: POST " + srv.URL + "/v1/chat/completions: response malformed\n"; code != 1 || stdout != "" || stderr != want {
					t.Errorf("exit %d, stdout %q, stderr %q; want exit 1 and stderr %q", code, stdout, stderr, want)
				}
				return
			}
			if code != 0 || stderr != "" || stdout != "4 records, 0 accepted, 4 rejected, 4 model calls, 0 cache hits\n" {
				t.Fatalf("exit %d, stdout %q, stderr %q", code, stdout, stderr)
			}
			rejects := rejectsOf(t, out)
			if len(rejects) != 4 {
				t.Fatalf("%d rejects, want 4", len(rejects))
			}
			for _, r := range rejects {
				if r.Reason != fault.reason {
					t.Errorf("record %d rejected by %s: %q, want %q", r.Index, r.Filter, r.Reason, fault.reason)
				}
				absent(t, "a reason", r.Reason, r.Filter)
				silent(t, "a reason", r.Reason)
				// The reply is kept as it came, where the reason must not repeat it.
				if strings.Contains(r.Raw, sentinel) != fault.inRaw {
					t.Errorf("record %d: raw %q", r.Index, r.Raw)
				}
				if r.JudgeReplies != nil {
					t.Errorf("record %d: a reject of the run has judge replies %q", r.Index, r.JudgeReplies)
				}
			}
		})
		t.Run("judge: "+fault.name, func(t *testing.T) {
			srv := newQAServer(t)
			dir := t.TempDir()
			recipe := writeQARecipe(t, dir, srv.URL)
			out, judged, cache := filepath.Join(dir, "out"), filepath.Join(dir, "judged"), filepath.Join(dir, "cache")
			if code, _, stderr := invoke("run", recipe, "-o", out, "--cache", cache); code != 0 {
				t.Fatalf("run: exit %d, stderr %q", code, stderr)
			}
			srv.setFault("judge", fault.name)
			code, stdout, stderr := invoke("judge", recipe, "--in", out, "-o", judged, "--cache", cache, "--parallel", "1")
			absent(t, "the console", stdout, stderr)
			silent(t, fault.name, stdout, stderr)
			if fault.reason == "" {
				if want := "datagen: record 0: POST " + srv.URL + "/v1/chat/completions: response malformed\n"; code != 1 || stdout != "" || stderr != want {
					t.Errorf("exit %d, stdout %q, stderr %q; want exit 1 and stderr %q", code, stdout, stderr, want)
				}
				if entries, _ := os.ReadDir(judged); len(entries) != 0 {
					t.Errorf("the failed pass left %d entries in the output directory", len(entries))
				}
				return
			}
			// A reply that does not count rejects the record: two answerable ones, and two unanswerable ones over two documents each.
			if code != 0 || stderr != "" || stdout != "4 records judged, 0 kept, 4 rejected, 6 model calls, 0 cache hits\n" {
				t.Fatalf("exit %d, stdout %q, stderr %q", code, stdout, stderr)
			}
			rejects := rejectsOf(t, judged)
			if len(rejects) != 4 {
				t.Fatalf("%d rejects, want 4", len(rejects))
			}
			for _, r := range rejects {
				if r.Filter != "judge" || !strings.HasPrefix(r.Reason, `the judge's reply about document "`) || !strings.HasSuffix(r.Reason, `" does not count: `+fault.reason) {
					t.Errorf("record %d rejected by %s: %q, want the judge's reply not to count: %s", r.Index, r.Filter, r.Reason, fault.reason)
				}
				// The raw text of a judge's reject is the record's line, which the judge did not write.
				absent(t, "a reject of the judge", r.Reason, r.Filter, r.Raw)
				silent(t, "a reason of the judge", r.Reason)
				// What the judge did write is kept as it came, one reply for each document of the record: a member of its own is there and nowhere else.
				if answerable := strings.Contains(r.Raw, `"answerable":true`); (answerable && len(r.JudgeReplies) != 1) || (!answerable && len(r.JudgeReplies) != 2) {
					t.Errorf("record %d: %d judge replies: %q", r.Index, len(r.JudgeReplies), r.JudgeReplies)
				}
				for _, reply := range r.JudgeReplies {
					if strings.Contains(reply, sentinel) != fault.inRaw {
						t.Errorf("record %d: the judge's reply is kept as %q", r.Index, reply)
					}
				}
			}
			for _, name := range []string{"data.jsonl", "manifest.json"} {
				data, err := os.ReadFile(filepath.Join(judged, name))
				if err != nil {
					t.Fatal(err)
				}
				absent(t, name, string(data))
			}
		})
	}
}

// trailingEndpoint is a raw loopback listener that plays both models as qaServer does, and after every complete response writes bytes no request asked for, at once and again a moment later.
func trailingEndpoint(t *testing.T, extra string) (endpoint string, answered *atomic.Int64) {
	t.Helper()
	models := newQAServer(t)
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	answered = &atomic.Int64{}
	var serving sync.WaitGroup
	serve := func(conn net.Conn) {
		defer conn.Close()
		reader := bufio.NewReader(conn)
		for {
			request, err := http.ReadRequest(reader)
			if err != nil {
				return
			}
			reply := httptest.NewRecorder()
			models.Config.Handler.ServeHTTP(reply, request)
			body := reply.Body.String()
			if _, err := fmt.Fprintf(conn, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s%s", len(body), body, extra); err != nil {
				return
			}
			answered.Add(1)
			// A client that kept the connection is waiting on it by now.
			time.Sleep(20 * time.Millisecond)
			if _, err := io.WriteString(conn, extra); err != nil {
				return
			}
		}
	}
	serving.Go(func() {
		for {
			conn, err := listener.Accept()
			if err != nil {
				return
			}
			serving.Go(func() { serve(conn) })
		}
	})
	t.Cleanup(func() {
		listener.Close()
		serving.Wait()
	})
	return "http://" + listener.Addr().String(), answered
}

func TestBytesAfterAResponseNeverReachTheConsole(t *testing.T) {
	binary := buildCommand(t)
	endpoint, answered := trailingEndpoint(t, "\r\n"+sentinel+" "+consoleMarker+"\r\n")
	dir := t.TempDir()
	recipe := writeQARecipe(t, dir, endpoint)
	out, judged, cache := filepath.Join(dir, "out"), filepath.Join(dir, "judged"), filepath.Join(dir, "cache")
	// The process itself: what the standard library prints on its own goes to the process's stderr, not to a writer the command was given.
	command := func(what, wantStdout string, args ...string) {
		t.Helper()
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		defer cancel()
		var stdout, stderr bytes.Buffer
		process := exec.CommandContext(ctx, binary, args...)
		process.Stdout, process.Stderr = &stdout, &stderr
		err := process.Run()
		for stream, printed := range map[string]string{"stdout": stdout.String(), "stderr": stderr.String()} {
			if strings.Contains(printed, sentinel) {
				t.Errorf("%s: %s holds the bytes the endpoint sent after its response: %q", what, stream, printed)
			}
		}
		silent(t, what, stdout.String(), stderr.String())
		if err != nil || stdout.String() != wantStdout || stderr.Len() != 0 {
			t.Errorf("%s: %v, stdout %q, stderr %q; want %q and nothing", what, err, stdout.String(), stderr.String(), wantStdout)
		}
	}
	command("run", "4 records, 4 accepted, 0 rejected, 4 model calls, 0 cache hits\n", "run", recipe, "-o", out, "--cache", cache, "--parallel", "2")
	command("judge", "4 records judged, 2 kept, 2 rejected, 6 model calls, 0 cache hits\n", "judge", recipe, "--in", out, "-o", judged, "--cache", cache, "--parallel", "2")
	if answered.Load() != 10 {
		t.Errorf("the endpoint answered %d requests, want the 4 of the run and the 6 of the judge pass", answered.Load())
	}
}
