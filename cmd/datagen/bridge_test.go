package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

const commandToken = "tok-Hd73kP0qWz51nXc8-uE6gT2rM9bV4"

// bridgeServer is a bridge that finishes every job at once: a rerank of 0.5 and unit vectors along the first axis, so every question is as like every other as can be.
func bridgeServer(t *testing.T, token string) (*httptest.Server, *atomic.Int64) {
	t.Helper()
	var jobs atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		if r.Header.Get("Authorization") != "Bearer "+token {
			w.WriteHeader(http.StatusUnauthorized)
			// The refusal repeats what it was sent.
			fmt.Fprintf(w, `{"error":{"code":"unauthorized","message":%q}}`, r.Header.Get("Authorization")+" "+consoleMarker)
			return
		}
		var job struct {
			Task  string `json:"task"`
			Input struct {
				Documents []string `json:"documents"`
				Texts     []string `json:"texts"`
			} `json:"input"`
		}
		json.Unmarshal(body, &job)
		n := jobs.Add(1)
		result := `{"model":"rerank-model","rankings":[{"index":0,"score":0.5}]}`
		if job.Task == "embed" {
			// The protocol's 384 dimensions: a one, then zeros.
			unit := "[1" + strings.Repeat(",0", 383) + "]"
			vectors := make([]string, len(job.Input.Texts))
			for i := range vectors {
				vectors[i] = unit
			}
			result = fmt.Sprintf(`{"model":"embed-model","dimensions":384,"vectors":[%s]}`, strings.Join(vectors, ","))
		}
		w.WriteHeader(http.StatusAccepted)
		fmt.Fprintf(w, `{"id":"%032x","task":%q,"status":"succeeded","timeout_ms":30000,"result":%s,"error":null}`, n, job.Task, result)
	}))
	t.Cleanup(srv.Close)
	return srv, &jobs
}

// writeBridgeRecipe is the qa recipe of the command tests with a bridge member.
func writeBridgeRecipe(t *testing.T, dir, model, bridge string) string {
	t.Helper()
	recipe := writeQARecipe(t, dir, model)
	text, err := os.ReadFile(recipe)
	if err != nil {
		t.Fatal(err)
	}
	with := strings.Replace(string(text), `"seed": 10,`, `"seed": 10,
  "bridge": {"endpoint": "`+bridge+`/v1"},`, 1)
	if with == string(text) {
		t.Fatal("the recipe was not changed")
	}
	if err := os.WriteFile(recipe, []byte(with), 0o644); err != nil {
		t.Fatal(err)
	}
	return recipe
}

// noToken fails the test when the command's output, or any file under the folder, holds the token.
func noToken(t *testing.T, folder string, printed ...string) {
	t.Helper()
	for _, text := range printed {
		if strings.Contains(text, commandToken) {
			t.Errorf("the command printed the token: %q", text)
		}
	}
	filepath.WalkDir(folder, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		data, readErr := os.ReadFile(path)
		if readErr != nil {
			t.Fatal(readErr)
		}
		if strings.Contains(string(data), commandToken) || strings.Contains(path, commandToken) {
			t.Errorf("%s holds the token", path)
		}
		return nil
	})
}

func TestRunWithABridgeSaysSoAndShowsNoToken(t *testing.T) {
	t.Setenv("DATAGEN_BRIDGE_TOKEN", commandToken)
	model := newQAServer(t)
	bridge, jobs := bridgeServer(t, commandToken)
	dir := t.TempDir()
	recipe := writeBridgeRecipe(t, dir, model.URL, bridge.URL)
	out, cache := filepath.Join(dir, "out"), filepath.Join(dir, "cache")
	code, stdout, stderr := invoke("run", recipe, "-o", out, "--cache", cache)
	if code != 0 || stderr != "" {
		t.Fatalf("exit %d, stderr %q", code, stderr)
	}
	lines := strings.Split(strings.TrimSuffix(stdout, "\n"), "\n")
	if len(lines) != 2 || !strings.HasSuffix(lines[0], "4 model calls, 0 cache hits") || !strings.Contains(lines[1], "bridge calls, 0 cache hits") {
		t.Errorf("stdout %q", stdout)
	}
	if jobs.Load() == 0 {
		t.Error("no job reached the bridge")
	}
	data, err := os.ReadFile(filepath.Join(out, "data.jsonl"))
	if err != nil || !strings.Contains(string(data), `"rerank_score":0.5`) || !strings.Contains(string(data), `"nearest_similarity":1,"nearest_index":`) {
		t.Errorf("data.jsonl %s, %v", data, err)
	}
	noToken(t, dir, stdout, stderr)
	silent(t, "a run with a bridge", stdout, stderr)

	// Again: no job and no model call, and the line says what the cache had.
	before := jobs.Load()
	code, stdout, stderr = invoke("run", recipe, "-o", out, "--cache", cache)
	if code != 0 || stderr != "" || jobs.Load() != before || !strings.HasPrefix(stdout, "4 records, 4 accepted, 0 rejected, 0 model calls, 4 cache hits\n0 bridge calls, ") {
		t.Errorf("exit %d, stdout %q, stderr %q, %d new jobs", code, stdout, stderr, jobs.Load()-before)
	}
	noToken(t, dir, stdout, stderr)
}

func TestRunWithABridgeThatRefusesTheTokenFailsWithoutShowingIt(t *testing.T) {
	t.Setenv("DATAGEN_BRIDGE_TOKEN", commandToken)
	model := newQAServer(t)
	bridge, _ := bridgeServer(t, "another-token")
	dir := t.TempDir()
	recipe := writeBridgeRecipe(t, dir, model.URL, bridge.URL)
	code, stdout, stderr := invoke("run", recipe, "-o", filepath.Join(dir, "out"), "--cache", filepath.Join(dir, "cache"))
	if code != 1 || stdout != "" || !strings.Contains(stderr, "bridge ") || !strings.Contains(stderr, "HTTP 401 (unauthorized)") {
		t.Fatalf("exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	noToken(t, dir, stdout, stderr)
	silent(t, "a refused token", stdout, stderr)
	if names, _ := filepath.Glob(filepath.Join(dir, "out", "*")); len(names) != 0 {
		t.Errorf("the output directory holds %v", names)
	}
}

func TestRunWithABridgeAndNoTokenAsksNothing(t *testing.T) {
	for name, set := range map[string]func(){
		"unset": func() { os.Unsetenv("DATAGEN_BRIDGE_TOKEN") },
		"empty": func() { t.Setenv("DATAGEN_BRIDGE_TOKEN", "") },
	} {
		t.Run(name, func(t *testing.T) {
			t.Setenv("DATAGEN_BRIDGE_TOKEN", commandToken)
			set()
			model := newQAServer(t)
			bridge, jobs := bridgeServer(t, commandToken)
			dir := t.TempDir()
			recipe := writeBridgeRecipe(t, dir, model.URL, bridge.URL)
			code, stdout, stderr := invoke("run", recipe, "-o", filepath.Join(dir, "out"), "--cache", filepath.Join(dir, "cache"))
			if code != 1 || stdout != "" || !strings.Contains(stderr, "DATAGEN_BRIDGE_TOKEN") {
				t.Fatalf("exit %d, stdout %q, stderr %q", code, stdout, stderr)
			}
			if model.generated.Load() != 0 || jobs.Load() != 0 {
				t.Errorf("%d model calls and %d jobs before the refusal", model.generated.Load(), jobs.Load())
			}
		})
	}
}

func TestRunWithABridgeThatEchoesTheTokenPrintsAndWritesNoToken(t *testing.T) {
	t.Setenv("DATAGEN_BRIDGE_TOKEN", commandToken)
	model := newQAServer(t)
	// A refusal whose error code and message are the token it was sent.
	echoing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.WriteHeader(http.StatusUnauthorized)
		fmt.Fprintf(w, `{"error":{"code":%q,"message":%q}}`, commandToken, r.Header.Get("Authorization"))
	}))
	t.Cleanup(echoing.Close)
	dir := t.TempDir()
	recipe := writeBridgeRecipe(t, dir, model.URL, echoing.URL)
	code, stdout, stderr := invoke("run", recipe, "-o", filepath.Join(dir, "out"), "--cache", filepath.Join(dir, "cache"))
	if code != 1 || stdout != "" || !strings.Contains(stderr, "HTTP 401 (an unknown error code)") {
		t.Fatalf("exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	noToken(t, dir, stdout, stderr)
}

func TestRunWithABridgeThatRepeatsTheTokenInAVectorPrintsAndWritesNoToken(t *testing.T) {
	// A token that is the digits of a valid vector's first components, which the bridge then returns.
	numeric := strings.Repeat("0.051031,", 5) + "0.051031"
	t.Setenv("DATAGEN_BRIDGE_TOKEN", numeric)
	model := newQAServer(t)
	vector := "[" + strings.TrimSuffix(strings.Repeat("0.051031,", 384), ",") + "]"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var job struct {
			Task  string `json:"task"`
			Input struct {
				Texts []string `json:"texts"`
			} `json:"input"`
		}
		json.Unmarshal(body, &job)
		result := `{"model":"rerank-model","rankings":[{"index":0,"score":0.5}]}`
		if job.Task == "embed" {
			vectors := make([]string, len(job.Input.Texts))
			for i := range vectors {
				vectors[i] = vector
			}
			result = `{"model":"embed-model","dimensions":384,"vectors":[` + strings.Join(vectors, ",") + `]}`
		}
		w.WriteHeader(http.StatusAccepted)
		fmt.Fprintf(w, `{"id":"%032x","task":%q,"status":"succeeded","result":%s,"error":null}`, 1, job.Task, result)
	}))
	t.Cleanup(srv.Close)
	dir := t.TempDir()
	recipe := writeBridgeRecipe(t, dir, model.URL, srv.URL)
	code, stdout, stderr := invoke("run", recipe, "-o", filepath.Join(dir, "out"), "--cache", filepath.Join(dir, "cache"))
	if code != 1 || stdout != "" || !strings.Contains(stderr, "bridge embed: the result holds a text it must not") {
		t.Fatalf("exit %d, stdout %q, stderr %q", code, stdout, stderr)
	}
	for _, text := range []string{stdout, stderr} {
		if strings.Contains(text, numeric) {
			t.Errorf("the command printed the token: %q", text)
		}
	}
	filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			if data, _ := os.ReadFile(path); strings.Contains(string(data), numeric) {
				t.Errorf("%s holds the token", path)
			}
		}
		return nil
	})
}

// B is a backslash, for tokens that are made of the escapes of JSON.
const B = "\\"

// bytesNowhere fails the test when what the command printed, or any file under the folder, holds the text.
func bytesNowhere(t *testing.T, folder, text string, printed ...string) {
	t.Helper()
	for _, p := range printed {
		if strings.Contains(p, text) {
			t.Errorf("the command printed the token: %q", p)
		}
	}
	filepath.WalkDir(folder, func(path string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			if data, _ := os.ReadFile(path); strings.Contains(string(data), text) {
				t.Errorf("%s holds the token", path)
			}
		}
		return nil
	})
}

func TestRunStopsWhenTheBytesAboutToBeWrittenSpellTheToken(t *testing.T) {
	for name, tc := range map[string]struct{ token, want string }{
		// Only after the cache's escaping of the stored result: the result itself has no backslash.
		"after the cache's escaping": {B + `"rerank-model` + B + `",` + B + `"rankings` + B + `":[{` + B + `"index` + B + `":0`, "bridge rerank: the cache entry about to be written holds a text it must not"},
		// Valid numbers of a row, which together are the token.
		"across the numbers of a row": {`0.5,"nearest_similarity":1,"nearest_index":0`, "the dataset row about to be written holds a text it must not"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Setenv("DATAGEN_BRIDGE_TOKEN", tc.token)
			model := newQAServer(t)
			bridge, _ := bridgeServer(t, tc.token)
			dir := t.TempDir()
			recipe := writeBridgeRecipe(t, dir, model.URL, bridge.URL)
			code, stdout, stderr := invoke("run", recipe, "-o", filepath.Join(dir, "out"), "--cache", filepath.Join(dir, "cache"))
			if code != 1 || stdout != "" || !strings.Contains(stderr, tc.want) {
				t.Fatalf("exit %d, stdout %q, stderr %q", code, stdout, stderr)
			}
			bytesNowhere(t, dir, tc.token, stdout, stderr)
			if names, _ := filepath.Glob(filepath.Join(dir, "out", "*")); len(names) != 0 {
				t.Errorf("the output directory holds %v", names)
			}
		})
	}
}
