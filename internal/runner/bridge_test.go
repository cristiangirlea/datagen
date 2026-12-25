package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/cristiangirlea/datagen/internal/bridge"
	"github.com/cristiangirlea/datagen/internal/cache"
	"github.com/cristiangirlea/datagen/internal/dataset"
	"github.com/cristiangirlea/datagen/internal/recipe"
)

const testToken = "tok-9Xk2vQ7mZ4pL1sB8nR3wD6-fT0hY5uC2e"

// leak is text a bridge puts into its own messages: it must never come back out of an error.
const leak = "FREE-TEXT-FROM-THE-BRIDGE"

// quickTiming keeps every wait of the client short.
var quickTiming = bridge.Timing{JobTimeout: time.Second, Deadline: 10 * time.Second, Poll: time.Millisecond, Retries: 3, RetryUnit: time.Millisecond}

type postedJob struct {
	N       int
	Task    string
	Input   json.RawMessage
	Timeout int
}

type fakeJob struct {
	n     int
	task  string
	input json.RawMessage
	gets  int
}

// fakeBridge is a scripted bridge of protocol v1: it checks what a client must send and records every request.
type fakeBridge struct {
	*httptest.Server
	mu      sync.Mutex
	token   string
	posts   []postedJob
	cancels []string
	flaws   []string
	jobs    map[string]*fakeJob
	live    int
	peak    int
	// polls is how many looks at a job it has been asked for.
	polls int
	// delivered is the jobs whose result was handed out.
	delivered []postedJob
	// Every request that reached it, whatever the answer.
	requests int

	// What the script may change; read under mu.
	// runs is how many looks at a job answer "running" before its end.
	runs int
	// submit replaces the answer to the n-th POST when it returns a status.
	submit func(n int, task string) (status int, retryAfter, code string)
	// outcome is how the job that came from the n-th POST ends; "running" never ends.
	outcome func(n int, task string) (state, code string)
	// model names the model of the job that came from the n-th POST.
	model func(task string, n int) string
	// embed gives the vector of a text; nil is vectorOf. dims is the dimensions the result states: 0 is the protocol's.
	embed func(text string) []float64
	dims  int
	// echo is put into every result as a member of its own and of each ranking: what a bridge that repeats what it was sent does.
	echo string
}

func newFakeBridge(t *testing.T) *fakeBridge {
	t.Helper()
	b := &fakeBridge{token: testToken, jobs: map[string]*fakeJob{}, runs: 1}
	b.Server = httptest.NewServer(http.HandlerFunc(b.handle))
	t.Cleanup(b.Close)
	return b
}

var trailingNumber = regexp.MustCompile(`(\d+)[?.]$`)

// number is the index a test text ends with: "QUESTION-TEXT 7?" and "ANSWER-TEXT 7." are 7.
func number(text string) int {
	m := trailingNumber.FindStringSubmatch(text)
	if m == nil {
		return 0
	}
	n, _ := strconv.Atoi(m[1])
	return n
}

// scoreText is the score the fake gives the answer of record n, as the text it puts into the result: the client must keep it as it is.
func scoreText(answer string) string { return fmt.Sprintf("0.%d125", number(answer)%10) }

func scoreValue(answer string) float64 {
	v, _ := strconv.ParseFloat(scoreText(answer), 64)
	return v
}

// pad is a vector as long as protocol v1's: the numbers given, then zeros.
func pad(parts ...float64) []float64 {
	v := make([]float64, bridge.EmbedDimensions)
	copy(v, parts)
	return v
}

// vectorOf is the unit vector of a question, to six decimals, in the protocol's 384 dimensions.
func vectorOf(question string) []float64 {
	theta := float64(number(question)) * 0.9
	round := func(x float64) float64 { return math.Round(x*1e6) / 1e6 }
	return pad(round(math.Cos(theta)), round(math.Sin(theta)))
}

// dotOf is the similarity as the tool must compute it: in order, each product rounded on its own.
func dotOf(a, b []float64) float64 {
	var sum float64
	for i := range a {
		sum += float64(a[i] * b[i])
	}
	return sum
}

func (b *fakeBridge) errorBody(code, auth string) string {
	// The message repeats everything a careless client could pass on.
	data, _ := json.Marshal(map[string]any{"error": map[string]string{"code": code, "message": leak + " " + marker + " " + questionText + " " + answerText + " " + auth}})
	return string(data)
}

func (b *fakeBridge) handle(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(io.LimitReader(r.Body, 1<<20))
	b.mu.Lock()
	defer b.mu.Unlock()
	b.requests++
	reply := func(status int, retryAfter, text string) {
		w.Header().Set("Content-Type", "application/json")
		if retryAfter != "" {
			w.Header().Set("Retry-After", retryAfter)
		}
		w.WriteHeader(status)
		io.WriteString(w, text)
	}
	if auth := r.Header.Get("Authorization"); auth != "Bearer "+b.token {
		reply(http.StatusUnauthorized, "", b.errorBody("unauthorized", auth))
		return
	}
	if r.Method == http.MethodPost {
		switch {
		case r.ContentLength < 0 || len(r.TransferEncoding) > 0:
			b.flaws = append(b.flaws, "no Content-Length")
		case r.Header.Get("Content-Type") != "application/json":
			b.flaws = append(b.flaws, "no JSON content type")
		case len(body) > bridge.MaxRequestBytes:
			b.flaws = append(b.flaws, "body over the limit")
		}
	}
	path := strings.TrimPrefix(r.URL.Path, "/v1/jobs")
	switch {
	case r.Method == http.MethodPost && path == "":
		b.submitJob(reply, body)
	case r.Method == http.MethodPost && strings.HasSuffix(path, "/cancel"):
		id := strings.TrimSuffix(strings.TrimPrefix(path, "/"), "/cancel")
		b.cancels = append(b.cancels, id)
		if j := b.jobs[id]; j != nil {
			reply(http.StatusOK, "", b.jobText(j, "cancelled", "", ""))
			return
		}
		reply(http.StatusNotFound, "", b.errorBody("not_found", ""))
	case r.Method == http.MethodGet && strings.HasPrefix(path, "/"):
		j := b.jobs[strings.TrimPrefix(path, "/")]
		if j == nil {
			reply(http.StatusNotFound, "", b.errorBody("not_found", ""))
			return
		}
		j.gets++
		b.polls++
		state, code := "running", ""
		if j.gets > b.runs {
			state, code = "succeeded", ""
			if b.outcome != nil {
				state, code = b.outcome(j.n, j.task)
			}
		}
		if state != "running" && state != "queued" {
			b.live--
		}
		result, errCode := "", ""
		if state == "succeeded" {
			b.delivered = append(b.delivered, postedJob{N: j.n, Task: j.task, Input: j.input})
			result = b.resultOf(j)
		} else if state != "running" {
			errCode = code
		}
		reply(http.StatusOK, "", b.jobText(j, state, result, errCode))
	default:
		reply(http.StatusNotFound, "", b.errorBody("not_found", ""))
	}
}

func (b *fakeBridge) submitJob(reply func(int, string, string), body []byte) {
	var in struct {
		Task      string          `json:"task"`
		Input     json.RawMessage `json:"input"`
		TimeoutMS int             `json:"timeout_ms"`
	}
	if json.Unmarshal(body, &in) != nil {
		reply(http.StatusBadRequest, "", b.errorBody("invalid_request", ""))
		return
	}
	n := len(b.posts) + 1
	b.posts = append(b.posts, postedJob{N: n, Task: in.Task, Input: in.Input, Timeout: in.TimeoutMS})
	if b.submit != nil {
		if status, retryAfter, code := b.submit(n, in.Task); status != 0 {
			reply(status, retryAfter, b.errorBody(code, ""))
			return
		}
	}
	id := fmt.Sprintf("%032x", n)
	j := &fakeJob{n: n, task: in.Task, input: in.Input}
	b.jobs[id] = j
	b.live++
	b.peak = max(b.peak, b.live)
	reply(http.StatusAccepted, "", b.jobText(j, "queued", "", ""))
}

func (b *fakeBridge) idOf(j *fakeJob) string { return fmt.Sprintf("%032x", j.n) }

func (b *fakeBridge) jobText(j *fakeJob, state, result, errCode string) string {
	if result == "" {
		result = "null"
	}
	errText := "null"
	if errCode != "" {
		errText = b.errorBody(errCode, "")
		errText = errText[len(`{"error":`) : len(errText)-1]
	}
	return fmt.Sprintf(`{"id":%q,"task":%q,"status":%q,"timeout_ms":1000,"result":%s,"error":%s,"progress":null}`, b.idOf(j), j.task, state, result, errText)
}

func (b *fakeBridge) modelName(task string, n int) string {
	if b.model != nil {
		return b.model(task, n)
	}
	return task + "-model-1"
}

func (b *fakeBridge) resultOf(j *fakeJob) string {
	switch j.task {
	case "rerank":
		var in struct {
			Query     string   `json:"query"`
			Documents []string `json:"documents"`
		}
		json.Unmarshal(j.input, &in)
		var ranked []string
		for i := range in.Documents {
			ranked = append(ranked, fmt.Sprintf(`{"index":%d,"score":%s}`, i, scoreText(in.Query)))
		}
		return fmt.Sprintf(`{"model":%q,"rankings":[%s]%s}`, b.modelName(j.task, j.n), strings.Join(ranked, ","), b.echoMember())
	case "embed":
		var in struct {
			Texts []string `json:"texts"`
		}
		json.Unmarshal(j.input, &in)
		vectors := make([][]float64, len(in.Texts))
		for i, t := range in.Texts {
			vectors[i] = vectorOf(t)
			if b.embed != nil {
				vectors[i] = b.embed(t)
			}
		}
		dimensions := bridge.EmbedDimensions
		if b.dims != 0 {
			dimensions = b.dims
		}
		data, _ := json.Marshal(map[string]any{"model": b.modelName(j.task, j.n), "dimensions": dimensions, "vectors": vectors})
		return strings.TrimSuffix(string(data), "}") + b.echoMember() + "}"
	}
	return "{}"
}

func (b *fakeBridge) echoMember() string {
	if b.echo == "" {
		return ""
	}
	return fmt.Sprintf(`,"echo":%q`, b.echo)
}

// total is every request that reached the bridge, polls and cancels included.
func (b *fakeBridge) total() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.requests
}

func (b *fakeBridge) deliveredJobs() []postedJob {
	b.mu.Lock()
	defer b.mu.Unlock()
	return append([]postedJob(nil), b.delivered...)
}

func (b *fakeBridge) posted() []postedJob {
	b.mu.Lock()
	defer b.mu.Unlock()
	return append([]postedJob(nil), b.posts...)
}

func (b *fakeBridge) count() int { return len(b.posted()) }

func (b *fakeBridge) polled() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.polls
}

func (b *fakeBridge) cancelled() []string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return append([]string(nil), b.cancels...)
}

func (b *fakeBridge) set(change func(b *fakeBridge)) {
	b.mu.Lock()
	defer b.mu.Unlock()
	change(b)
}

// bridgeSpace is a qa space whose recipe has a bridge member, with a fake bridge and a fake model beside it.
type bridgeSpace struct {
	*qaSpace
	b *fakeBridge
}

func newBridgeSpace(t *testing.T) *bridgeSpace {
	t.Helper()
	t.Setenv(bridge.TokenEnv, testToken)
	s := &bridgeSpace{qaSpace: newQASpace(t), b: newFakeBridge(t)}
	s.edit(`"seed": 100,`, `"seed": 100,
  "bridge": {"endpoint": "`+s.b.URL+`/v1"},`)
	return s
}

func (s *bridgeSpace) runInto(ctx context.Context, out, cacheDir string, parallel int) (Summary, error) {
	return Run(ctx, Options{Recipe: s.recipe, Out: out, Cache: cacheDir, Parallel: parallel, Client: fastClient(), BridgeTiming: &quickTiming})
}

func (s *bridgeSpace) runBridge(parallel int) (Summary, error) {
	return s.runInto(context.Background(), s.out, s.cache, parallel)
}

func (s *bridgeSpace) mustRunBridge(parallel int) Summary {
	s.t.Helper()
	summary, err := s.runBridge(parallel)
	if err != nil {
		s.t.Fatalf("Run: %v", err)
	}
	return summary
}

// fixedScenario is the generation the pinned bytes below come from: the first answerable record from the third on quotes what its document does not say, and the last record asks the question of record 1. It returns the index of the first.
func fixedScenario(s *qaSpace) (ungrounded int) {
	answerable, _ := s.kinds()
	for _, i := range answerable {
		if i >= 2 {
			ungrounded = i
			break
		}
	}
	s.sc.setGenerate(func(index int, a asked) (string, string) {
		switch {
		case index == ungrounded:
			return qaReply(questionOf(index), answerOf(index), "A passage that is not in the document."), "stop"
		case index == 11:
			if strings.Contains(a.Schema, `"answer"`) {
				return qaReply(questionOf(1), answerOf(11), quoteOf(mentioned(a.User)[0].Text)), "stop"
			}
			return qaReply(questionOf(1), "", ""), "stop"
		}
		return "", ""
	})
	return ungrounded
}

// What a run of fixedScenario wrote before the bridge existed, byte for byte: the dataset of a recipe without a bridge member must stay these bytes.
const (
	fixedData = `{"index":0,"answerable":false,"document_id":null,"document_ids":["boat","door"],"categories":{"type":"how-to","persona":"an expert"},"question":"QUESTION-TEXT 0?"}
{"index":1,"answerable":false,"document_id":null,"document_ids":["bell","door"],"categories":{"type":"factual","persona":"a novice"},"question":"QUESTION-TEXT 1?"}
{"index":3,"answerable":true,"document_id":"door","document_ids":["door"],"categories":{"type":"how-to","persona":"an expert"},"question":"QUESTION-TEXT 3?","answer":"ANSWER-TEXT 3.","quote":"The red door opens at nine. ZEBRA-MARKER-7731"}
{"index":4,"answerable":false,"document_id":null,"document_ids":["door","lamp"],"categories":{"type":"factual","persona":"an expert"},"question":"QUESTION-TEXT 4?"}
{"index":5,"answerable":false,"document_id":null,"document_ids":["lamp","bell"],"categories":{"type":"how-to","persona":"a novice"},"question":"QUESTION-TEXT 5?"}
{"index":6,"answerable":true,"document_id":"bell","document_ids":["bell"],"categories":{"type":"factual","persona":"an expert"},"question":"QUESTION-TEXT 6?","answer":"ANSWER-TEXT 6.","quote":"The bell rings in fog. ZEBRA-MARKER-7731"}
{"index":7,"answerable":false,"document_id":null,"document_ids":["boat","lamp"],"categories":{"type":"how-to","persona":"a novice"},"question":"QUESTION-TEXT 7?"}
{"index":8,"answerable":true,"document_id":"bell","document_ids":["bell"],"categories":{"type":"factual","persona":"an expert"},"question":"QUESTION-TEXT 8?","answer":"ANSWER-TEXT 8.","quote":"The bell rings in fog. ZEBRA-MARKER-7731"}
{"index":9,"answerable":false,"document_id":null,"document_ids":["door","lamp"],"categories":{"type":"how-to","persona":"a novice"},"question":"QUESTION-TEXT 9?"}
{"index":10,"answerable":true,"document_id":"bell","document_ids":["bell"],"categories":{"type":"factual","persona":"an expert"},"question":"QUESTION-TEXT 10?","answer":"ANSWER-TEXT 10.","quote":"The bell rings in fog. ZEBRA-MARKER-7731"}
`
	fixedRejects = `{"index":2,"filter":"grounded","reason":"the quote is not in document \"door\"","raw":"{\"question\":\"QUESTION-TEXT 2?\",\"answer\":\"ANSWER-TEXT 2.\",\"quote\":\"A passage that is not in the document.\"}"}
{"index":11,"filter":"duplicate","reason":"the question is that of record 1","raw":"{\"question\":\"QUESTION-TEXT 1?\",\"answer\":\"ANSWER-TEXT 11.\",\"quote\":\"The lamp is lit before sunset. ZEBRA-MARKER-7731\"}"}
`
	fixedManifest = `{
  "recipe": {
    "sha256": "RECIPE-SHA256",
    "name": "handbook",
    "kind": "qa"
  },
  "endpoint": "SERVER/v1",
  "model": {
    "id": "generator",
    "file_sha256": "00000000000000000000000000000000000000000000000000000000000000aa",
    "family": "family-a"
  },
  "sampling": {
    "temperature": 0.8,
    "max_tokens": 64
  },
  "seed": 100,
  "corpus": {
    "sha256": "12fd8628c81aad8b23812ca173f509a3d4c16b39f3c8dce328955e23480f63ff",
    "documents": 4
  },
  "counts": {
    "records": 12,
    "accepted": 10,
    "rejected": 2
  },
  "filters": [
    {
      "name": "complete",
      "checked": 12,
      "rejected": 0,
      "acceptance_rate": 1
    },
    {
      "name": "schema",
      "checked": 12,
      "rejected": 0,
      "acceptance_rate": 1
    },
    {
      "name": "grounded",
      "checked": 6,
      "rejected": 1,
      "acceptance_rate": 0.8333333333333334
    },
    {
      "name": "duplicate",
      "checked": 11,
      "rejected": 1,
      "acceptance_rate": 0.9090909090909091
    }
  ],
  "files": {
    "data.jsonl": {
      "sha256": "3925d4e2af036916f24fd1b741269875eaf9a0e54e17edc9b976ec694f5b9629"
    },
    "rejects.jsonl": {
      "sha256": "28927854410b8acac2ba4a248cc8271308bb14db77a0cecaaf3f13591bc83cfb"
    }
  }
}
`
)

// signalLine is a line of a dataset written with a bridge; the pointers tell an absent member from a zero.
type signalLine struct {
	qaLine
	RerankScore       *float64 `json:"rerank_score"`
	NearestSimilarity *float64 `json:"nearest_similarity"`
	NearestIndex      *int     `json:"nearest_index"`
}

// withoutSignals is a line as it was written before the bridge: the members the bridge adds come last, so cutting them gives the old bytes.
func withoutSignals(line string) string {
	for _, member := range []string{`,"rerank_score":`, `,"nearest_similarity":`} {
		if at := strings.Index(line, member); at >= 0 {
			return line[:at] + "}"
		}
	}
	return line
}

func TestBridgeSignalsAreRecorded(t *testing.T) {
	s := newBridgeSpace(t)
	ungrounded := fixedScenario(s.qaSpace)
	summary := s.mustRunBridge(4)
	// Four answerable records are accepted and each has its rerank job; the ten questions go in one embed job.
	if want := (Summary{Records: 12, Accepted: 10, Rejected: 2, Calls: 12, BridgeCalls: 5}); summary != want {
		t.Fatalf("summary %+v, want %+v", summary, want)
	}
	got := s.dataset()
	// Nothing is rejected on a signal: the rejects are the two the filters gave before the bridge existed.
	if got[1] != fixedRejects {
		t.Errorf("rejects.jsonl %q, want %q", got[1], fixedRejects)
	}
	lines := decodeLines[signalLine](t, got[0])
	var oldLines []string
	for line := range strings.SplitSeq(strings.TrimSuffix(got[0], "\n"), "\n") {
		oldLines = append(oldLines, withoutSignals(line))
	}
	if strings.Join(oldLines, "\n")+"\n" != fixedData {
		t.Errorf("without its signals data.jsonl is not what it was before the bridge:\n%s", strings.Join(oldLines, "\n"))
	}
	var questions []string
	var indices []int
	for _, l := range lines {
		indices = append(indices, *l.Index)
		questions = append(questions, l.Question)
	}
	for _, i := range []int{2, 11} {
		if slices.Contains(indices, i) {
			t.Fatalf("record %d, which the filters reject, is in data.jsonl", i)
		}
	}
	if slices.Contains(indices, ungrounded) {
		t.Fatalf("record %d is not grounded", ungrounded)
	}
	raw := strings.Split(strings.TrimSuffix(got[0], "\n"), "\n")
	reranked := 0
	for p, l := range lines {
		if *l.Answerable {
			reranked++
			if l.RerankScore == nil || *l.RerankScore != scoreValue(*l.Answer) {
				t.Errorf("record %d: rerank_score %v, want %s", *l.Index, l.RerankScore, scoreText(*l.Answer))
			}
			// The text the bridge sent, as it was.
			_, after, _ := strings.Cut(raw[p], `"rerank_score":`)
			if !strings.HasPrefix(after, scoreText(*l.Answer)+",") && !strings.HasPrefix(after, scoreText(*l.Answer)+"}") {
				t.Errorf("record %d: the score is written %q, the bridge sent %s", *l.Index, after, scoreText(*l.Answer))
			}
		} else if l.RerankScore != nil {
			t.Errorf("record %d is unanswerable and has a rerank score", *l.Index)
		}
		if p == 0 {
			if l.NearestIndex != nil || l.NearestSimilarity != nil {
				t.Errorf("the first accepted record has a nearest question: %+v", l)
			}
			continue
		}
		// The best of the earlier accepted questions, by the bridge's vectors; the earliest on a tie.
		best, bestAt := math.Inf(-1), -1
		for q := range p {
			if sim := dotOf(vectorOf(questions[p]), vectorOf(questions[q])); sim > best {
				best, bestAt = sim, q
			}
		}
		if l.NearestSimilarity == nil || l.NearestIndex == nil || *l.NearestSimilarity != best || *l.NearestIndex != indices[bestAt] {
			t.Errorf("record %d: nearest %v at %v, want %v at %d", *l.Index, l.NearestSimilarity, l.NearestIndex, best, indices[bestAt])
		}
	}
	if reranked != 4 {
		t.Errorf("%d records have a rerank score, want 4", reranked)
	}
	manifest := manifestOf(t, got[2])
	if want := (&dataset.BridgeInfo{Endpoint: s.b.URL + "/v1", RerankModel: "rerank-model-1", EmbedModel: "embed-model-1"}); manifest.Bridge == nil || *manifest.Bridge != *want {
		t.Errorf("manifest bridge %+v, want %+v", manifest.Bridge, want)
	}
	if manifest.Counts != (dataset.Counts{Records: 12, Accepted: 10, Rejected: 2}) {
		t.Errorf("counts %+v", manifest.Counts)
	}
	s.complete()
	// What the bridge was sent: the answer against its document, and the accepted questions in record order.
	var embedded []string
	for _, post := range s.b.posted() {
		if post.Timeout < 100 || post.Timeout > 300000 {
			t.Errorf("job %d has timeout_ms %d", post.N, post.Timeout)
		}
		switch post.Task {
		case "rerank":
			var in struct {
				Query     string   `json:"query"`
				Documents []string `json:"documents"`
			}
			json.Unmarshal(post.Input, &in)
			// The answer against the whole text of the document the tool sampled for that record, not the quote or a part of it.
			index := number(in.Query)
			if len(in.Documents) != 1 || in.Query != answerOf(index) || in.Documents[0] != s.load().Sample(index).Documents[0].Text {
				t.Errorf("rerank input %s", post.Input)
			}
		case "embed":
			var in struct {
				Texts []string `json:"texts"`
			}
			json.Unmarshal(post.Input, &in)
			embedded = append(embedded, in.Texts...)
		}
	}
	if strings.Join(embedded, "|") != strings.Join(questions, "|") {
		t.Errorf("embedded %v, want the accepted questions %v", embedded, questions)
	}
	if len(s.b.flaws) > 0 {
		t.Errorf("the client broke the protocol: %v", s.b.flaws)
	}
	// The token goes to the bridge and to no one else.
	for _, c := range s.f.seen() {
		if strings.Contains(fmt.Sprint(c.Header), testToken) || c.Header.Get("Authorization") != "" {
			t.Errorf("the model server was sent an Authorization header")
		}
	}
}

func TestBridgeSecondRunMakesNoCallsAndWritesTheSameBytes(t *testing.T) {
	s := newBridgeSpace(t)
	fixedScenario(s.qaSpace)
	s.mustRunBridge(4)
	first := s.dataset()
	models, jobs, requests := s.f.count(), s.b.count(), s.b.total()
	// Into the same directory: it verifies and writes nothing.
	summary := s.mustRunBridge(4)
	if want := (Summary{Records: 12, Accepted: 10, Rejected: 2, CacheHits: 12, BridgeCacheHits: 5}); summary != want {
		t.Fatalf("second run %+v, want %+v", summary, want)
	}
	// Every request counts: a stray poll or cancel is a call too.
	if s.f.count() != models || s.b.total() != requests {
		t.Fatalf("the second run called the model %d times and the bridge %d times", s.f.count()-models, s.b.total()-requests)
	}
	if s.dataset() != first {
		t.Error("the second run changed the dataset")
	}
	// Into another directory: the same bytes.
	other := filepath.Join(filepath.Dir(s.out), "other")
	if _, err := s.runInto(context.Background(), other, s.cache, 1); err != nil {
		t.Fatal(err)
	}
	if files(t, other) != first {
		t.Error("another directory got other bytes")
	}
	if s.f.count() != models || s.b.total() != requests || s.b.count() != jobs {
		t.Fatalf("the run into another directory called the model or the bridge")
	}
}

func TestWithoutBridgeMemberTheBytesAreThoseOfBefore(t *testing.T) {
	s := newQASpace(t)
	fixedScenario(s)
	s.mustRun(4)
	got := s.dataset()
	manifest := strings.ReplaceAll(strings.ReplaceAll(got[2], hashOf(qaRecipeText(s.f.URL, s.f.URL)), "RECIPE-SHA256"), s.f.URL, "SERVER")
	if got[0] != fixedData || got[1] != fixedRejects || manifest != fixedManifest {
		t.Errorf("the dataset of a recipe without a bridge is not what it was:\ndata %s\nrejects %s\nmanifest %s", got[0], got[1], manifest)
	}
}

// walk is every file under the folders, by path.
func walk(t *testing.T, folders ...string) map[string]string {
	t.Helper()
	found := map[string]string{}
	for _, folder := range folders {
		filepath.WalkDir(folder, func(path string, d os.DirEntry, err error) error {
			if err == nil && !d.IsDir() {
				data, readErr := os.ReadFile(path)
				if readErr != nil {
					t.Fatal(readErr)
				}
				found[path] = string(data)
			}
			return nil
		})
	}
	return found
}

func TestBridgeTokenIsReadFromTheEnvironmentOnly(t *testing.T) {
	s := newBridgeSpace(t)
	for name, token := range map[string]string{"empty": "", "of 31 characters": "SECRET-" + strings.Repeat("x", 24), "with a space": "sp ace-SECRET", "with a newline": "new\nline-SECRET"} {
		t.Run(name, func(t *testing.T) {
			t.Setenv(bridge.TokenEnv, token)
			_, err := s.runBridge(4)
			if err == nil || (token == "" && !strings.Contains(err.Error(), bridge.TokenEnv)) || strings.Contains(err.Error(), "SECRET") {
				t.Fatalf("error %v", err)
			}
			// Before any model call, any bridge call and the output directory.
			if s.f.count() != 0 || s.b.requests != 0 {
				t.Errorf("%d model calls and %d bridge requests before the refusal", s.f.count(), s.b.requests)
			}
			if _, err := os.Stat(s.out); err == nil {
				t.Error("the output directory was created")
			}
		})
	}
	// Unset is not empty to the shell, but is to the program.
	os.Unsetenv(bridge.TokenEnv)
	if _, err := s.runBridge(4); err == nil || !strings.Contains(err.Error(), bridge.TokenEnv) {
		t.Errorf("unset token: %v", err)
	}
}

func TestBridgeTokenIsNowhereInWhatTheToolWrites(t *testing.T) {
	check := func(t *testing.T, s *bridgeSpace, outputs ...string) {
		t.Helper()
		for path, text := range walk(t, filepath.Dir(s.recipe)) {
			if strings.Contains(text, testToken) || strings.Contains(path, testToken) {
				t.Errorf("%s holds the token", path)
			}
		}
		for _, out := range outputs {
			if strings.Contains(out, testToken) {
				t.Errorf("the token is in %q", out)
			}
		}
	}
	t.Run("a run that finishes", func(t *testing.T) {
		s := newBridgeSpace(t)
		summary := s.mustRunBridge(4)
		check(t, s, fmt.Sprintf("%v %+v", summary, summary))
	})
	t.Run("a bridge that refuses the token", func(t *testing.T) {
		s := newBridgeSpace(t)
		s.b.set(func(b *fakeBridge) { b.token = "another-token" })
		_, err := s.runBridge(4)
		if err == nil || !strings.Contains(err.Error(), "HTTP 401 (unauthorized)") {
			t.Fatalf("error %v", err)
		}
		check(t, s, err.Error())
		// The 401's message repeats the header it was sent.
		if strings.Contains(err.Error(), leak) {
			t.Errorf("the bridge's message is in the error: %v", err)
		}
	})
}

func TestBridgeFailuresStopTheRunAndTheNextRunFinishes(t *testing.T) {
	// Each case breaks the bridge for every job but the first one a worker sends ("after 1"), so that some results are cached before the run stops.
	cases := []struct {
		name   string
		break_ func(b *fakeBridge)
		want   string
	}{
		{"busy", func(b *fakeBridge) {
			b.submit = func(n int, task string) (int, string, string) {
				if n > 1 {
					return http.StatusTooManyRequests, "1", "capacity_exceeded"
				}
				return 0, "", ""
			}
		}, "HTTP 429 (capacity_exceeded) after 3 retries"},
		{"draining", func(b *fakeBridge) {
			b.submit = func(n int, task string) (int, string, string) {
				if n > 1 {
					return http.StatusServiceUnavailable, "1", "draining"
				}
				return 0, "", ""
			}
		}, "HTTP 503 (draining) after 3 retries"},
		{"failed", func(b *fakeBridge) {
			b.outcome = func(n int, task string) (string, string) {
				if n > 1 {
					return "failed", "task_failed"
				}
				return "succeeded", ""
			}
		}, "job failed (task_failed)"},
		{"timed out", func(b *fakeBridge) {
			b.outcome = func(n int, task string) (string, string) {
				if n > 1 {
					return "timed_out", "deadline_exceeded"
				}
				return "succeeded", ""
			}
		}, "job timed_out (deadline_exceeded)"},
		{"cancelled", func(b *fakeBridge) {
			b.outcome = func(n int, task string) (string, string) {
				if n > 1 {
					return "cancelled", ""
				}
				return "succeeded", ""
			}
		}, "job cancelled"},
		{"slow", func(b *fakeBridge) {
			b.outcome = func(n int, task string) (string, string) {
				if n > 1 {
					return "running", ""
				}
				return "succeeded", ""
			}
		}, "no result within 2s (status running); cancel was requested"},
	}
	// Every job of an uninterrupted run, by task and exact input.
	reference := newBridgeSpace(t)
	fixedScenario(reference.qaSpace)
	reference.mustRunBridge(1)
	everyJob := jobSet(reference.b.posted())
	if len(everyJob) != 5 {
		t.Fatalf("an uninterrupted run has %d distinct jobs, want 5", len(everyJob))
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newBridgeSpace(t)
			fixedScenario(s.qaSpace)
			tc.break_(s.b)
			timing := quickTiming
			if tc.name == "slow" {
				// Only this case waits its deadline out: long enough for a busy machine to finish the first job and submit the second.
				timing.Deadline = 2 * time.Second
			}
			// A job that never ends is looked at often enough to be seen to run, not to use up the machine's ports.
			timing.Poll = 20 * time.Millisecond
			// One worker: the first job is cached before the second breaks.
			_, err := Run(context.Background(), Options{Recipe: s.recipe, Out: s.out, Cache: s.cache, Parallel: 1, Client: fastClient(), BridgeTiming: &timing})
			if err == nil || !strings.Contains(err.Error(), tc.want) || !strings.Contains(err.Error(), "bridge ") {
				t.Fatalf("error %v, want one with %q", err, tc.want)
			}
			for _, text := range []string{marker, questionText, answerText, leak, testToken, "red door"} {
				if strings.Contains(err.Error(), text) {
					t.Errorf("the error holds %q: %v", text, err)
				}
			}
			if tc.name == "slow" && len(s.b.cancelled()) == 0 {
				t.Error("the job that was waited for was not cancelled")
			}
			// Nothing is published; the temporary files are gone.
			if names := s.outNames(); len(names) != 0 {
				t.Errorf("the output directory holds %v", names)
			}
			cachedBefore := len(s.entries()) - 12
			if cachedBefore < 1 {
				t.Fatalf("no bridge result was cached before the failure")
			}
			done := jobSet(s.b.deliveredJobs())
			// The bridge is well again: the next run asks for nothing that is cached.
			s.b.set(func(b *fakeBridge) { b.submit, b.outcome = nil, nil })
			modelCalls, jobs := s.f.count(), s.b.count()
			summary, err := s.runBridge(4)
			if err != nil {
				t.Fatalf("the next run: %v", err)
			}
			if s.f.count() != modelCalls || summary.Calls != 0 {
				t.Errorf("the next run made %d model calls", s.f.count()-modelCalls)
			}
			if summary.BridgeCacheHits != cachedBefore || summary.BridgeCalls != 5-cachedBefore || s.b.count()-jobs != summary.BridgeCalls {
				t.Errorf("the next run made %d bridge calls and had %d results cached: %+v; %d results were cached before", s.b.count()-jobs, summary.BridgeCacheHits, summary, cachedBefore)
			}
			// The jobs of the next run are those that had no result: none of a result that was cached, and with those every job there is.
			again := jobSet(s.b.posted()[jobs:])
			for job := range again {
				if done[job] {
					t.Errorf("the next run asked again for a job whose result was cached: %s", job)
				}
			}
			for job := range everyJob {
				if !done[job] && !again[job] {
					t.Errorf("no run asked for %s", job)
				}
			}
			for job := range again {
				if !everyJob[job] {
					t.Errorf("the next run asked for a job the first run's recipe does not have: %s", job)
				}
			}
			s.complete()
		})
	}
}

// jobSet is the jobs by their task and their exact input.
func jobSet(jobs []postedJob) map[string]bool {
	set := map[string]bool{}
	for _, job := range jobs {
		set[job.Task+" "+string(job.Input)] = true
	}
	return set
}

func TestBridgeThatIsDownStopsTheRun(t *testing.T) {
	s := newBridgeSpace(t)
	s.b.Close()
	_, err := s.runBridge(4)
	if err == nil || !strings.Contains(err.Error(), "connection failed") || !strings.Contains(err.Error(), "bridge ") {
		t.Fatalf("error %v", err)
	}
	for _, text := range []string{marker, questionText, answerText, testToken} {
		if strings.Contains(err.Error(), text) {
			t.Errorf("the error holds %q: %v", text, err)
		}
	}
	if names := s.outNames(); len(names) != 0 {
		t.Errorf("the output directory holds %v", names)
	}
	// The model's replies were paid for and are cached.
	if modelCalls := s.f.count(); modelCalls != 12 {
		t.Errorf("%d model calls", modelCalls)
	}
}

func TestBridgeInputsBeyondTheLimitsAreRefusedBeforeAnyJob(t *testing.T) {
	long := strings.Repeat("x", bridge.MaxTextChars+1)
	cases := []struct {
		name    string
		prepare func(s *bridgeSpace)
		want    string
	}{
		{"a document", func(s *bridgeSpace) {
			docs := make([]string, len(qaDocuments))
			for i, d := range qaDocuments {
				docs[i] = fmt.Sprintf(`{"id":%q,"text":%q}`, d.ID, d.Text+" "+long)
			}
			s.writeCorpus(strings.Join(docs, "\n") + "\n")
		}, "document "},
		{"an answer", func(s *bridgeSpace) {
			s.sc.setGenerate(func(index int, a asked) (string, string) {
				if strings.Contains(a.Schema, `"answer"`) {
					return qaReply(questionOf(index), long, quoteOf(mentioned(a.User)[0].Text)), "stop"
				}
				return "", ""
			})
		}, "the answer is longer than the bridge's limit of 8192 characters"},
		{"a question", func(s *bridgeSpace) {
			s.sc.setGenerate(func(index int, a asked) (string, string) {
				// Each its own: a repeated question would be a duplicate and rejected.
				question := long + strconv.Itoa(index)
				if strings.Contains(a.Schema, `"answer"`) {
					return qaReply(question, answerOf(index), quoteOf(mentioned(a.User)[0].Text)), "stop"
				}
				return qaReply(question, "", ""), "stop"
			})
		}, "the question is longer than the bridge's limit of 8192 characters"},
		{"a blank answer", func(s *bridgeSpace) {
			s.sc.setGenerate(func(index int, a asked) (string, string) {
				if strings.Contains(a.Schema, `"answer"`) {
					return qaReply(questionOf(index), " \t ", quoteOf(mentioned(a.User)[0].Text)), "stop"
				}
				return "", ""
			})
		}, "the answer has no character but whitespace"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newBridgeSpace(t)
			tc.prepare(s)
			_, err := s.runBridge(4)
			if err == nil || !strings.Contains(err.Error(), tc.want) || !strings.Contains(err.Error(), "record ") {
				t.Fatalf("error %v, want one with %q", err, tc.want)
			}
			for _, text := range []string{marker, "xxxxxxxx", questionText, answerText, "red door"} {
				if strings.Contains(err.Error(), text) {
					t.Errorf("the error holds %q: %v", text, err)
				}
			}
			if s.b.requests != 0 {
				t.Errorf("%d requests reached the bridge", s.b.requests)
			}
			// A document is known to be too long before the first model call, and is named by its id.
			if tc.name == "a document" {
				if s.f.count() != 0 || !regexp.MustCompile(`document "(door|lamp|boat|bell)" is longer`).MatchString(err.Error()) {
					t.Errorf("%d model calls; error %v", s.f.count(), err)
				}
			}
			if _, statErr := os.Stat(s.out); tc.name == "a document" {
				if statErr == nil {
					t.Error("the output directory was created for a recipe that was refused")
				}
			} else if names := s.outNames(); len(names) != 0 {
				t.Errorf("the output directory holds %v", names)
			}
		})
	}
}

func TestBridgeModelThatChangesStopsTheRun(t *testing.T) {
	t.Run("between jobs of one run", func(t *testing.T) {
		s := newBridgeSpace(t)
		s.edit(`"count": 12`, `"count": 70`)
		// 70 questions are three embed jobs of at most 32.
		embeds := 0
		s.b.set(func(b *fakeBridge) {
			b.model = func(task string, n int) string {
				if task == "embed" {
					embeds++
					if embeds > 1 {
						return "embed-model-2"
					}
				}
				return task + "-model-1"
			}
		})
		_, err := s.runBridge(1)
		if err == nil || !strings.Contains(err.Error(), "bridge embed: the bridge's model changed between results") {
			t.Fatalf("error %v", err)
		}
		if names := s.outNames(); len(names) != 0 {
			t.Errorf("the output directory holds %v", names)
		}
	})
	t.Run("between a cached result and a fresh one", func(t *testing.T) {
		s := newBridgeSpace(t)
		s.b.set(func(b *fakeBridge) {
			b.submit = func(n int, task string) (int, string, string) {
				if n > 2 {
					return http.StatusServiceUnavailable, "1", "draining"
				}
				return 0, "", ""
			}
		})
		if _, err := s.runBridge(1); err == nil {
			t.Fatal("the first run should stop")
		}
		s.b.set(func(b *fakeBridge) {
			b.submit = nil
			b.model = func(task string, n int) string { return task + "-model-2" }
		})
		_, err := s.runBridge(1)
		if err == nil || !strings.Contains(err.Error(), "bridge rerank: the bridge's model changed between results") || !strings.Contains(err.Error(), "new cache") {
			t.Fatalf("error %v", err)
		}
	})
}

func TestBridgeOutputIsTheSameAtAnyParallelAndInBatches(t *testing.T) {
	s := newBridgeSpace(t)
	s.edit(`"count": 12`, `"count": 70`)
	var outputs [][3]string
	for _, parallel := range []int{1, 16} {
		dir := filepath.Join(filepath.Dir(s.out), fmt.Sprint("parallel-", parallel))
		before := s.b.count()
		if _, err := s.runInto(context.Background(), filepath.Join(dir, "out"), filepath.Join(dir, "cache"), parallel); err != nil {
			t.Fatal(err)
		}
		outputs = append(outputs, files(t, filepath.Join(dir, "out")))
		var batches []int
		for _, post := range s.b.posted()[before:] {
			if post.Task == "embed" {
				var in struct {
					Texts []string `json:"texts"`
				}
				json.Unmarshal(post.Input, &in)
				batches = append(batches, len(in.Texts))
			}
		}
		// The accepted questions are packed in order, 32 to a job; with more workers the jobs reach the bridge in another order.
		accepted := len(decodeLines[signalLine](t, outputs[len(outputs)-1][0]))
		slices.SortFunc(batches, func(a, b int) int { return b - a })
		if !slices.Equal(batches, []int{32, 32, accepted - 64}) {
			t.Errorf("parallel %d: embed jobs of %v texts for %d accepted records, want 32, 32 and the rest", parallel, batches, accepted)
		}
	}
	if s.b.peak > 4 {
		t.Errorf("%d jobs at the bridge at once, want at most 4", s.b.peak)
	}
	if outputs[0] != outputs[1] {
		t.Error("another --parallel gave other files")
	}
}

func TestBridgeJobsAreCancelledWhenTheRunIsStopped(t *testing.T) {
	s := newBridgeSpace(t)
	s.b.set(func(b *fakeBridge) {
		b.outcome = func(n int, task string) (string, string) { return "running", "" }
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		// Once a job's id is known to the client, which is when it can be cancelled.
		for s.b.polled() < 1 {
			time.Sleep(time.Millisecond)
		}
		cancel()
	}()
	timing := quickTiming
	timing.Poll = 5 * time.Millisecond
	_, err := Run(ctx, Options{Recipe: s.recipe, Out: s.out, Cache: s.cache, Parallel: 4, Client: fastClient(), BridgeTiming: &timing})
	if err == nil || !strings.Contains(err.Error(), "interrupted") {
		t.Fatalf("error %v", err)
	}
	if len(s.b.cancelled()) == 0 {
		t.Error("no job was cancelled")
	}
	if names := s.outNames(); len(names) != 0 {
		t.Errorf("the output directory holds %v", names)
	}
}

func TestBridgeRedirectIsNotFollowed(t *testing.T) {
	s := newBridgeSpace(t)
	// A bridge that sends every request, token included, to the model server.
	elsewhere := s.f.URL
	redirecting := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, elsewhere+r.URL.Path, http.StatusTemporaryRedirect)
	}))
	t.Cleanup(redirecting.Close)
	s.edit(s.b.URL, redirecting.URL)
	_, err := s.runBridge(4)
	if err == nil || !strings.Contains(err.Error(), "redirects are not followed") {
		t.Fatalf("error %v", err)
	}
	for _, c := range s.f.seen() {
		if c.Path == "/v1/jobs" || c.Header.Get("Authorization") != "" {
			t.Errorf("the model server received %s %s with authorization %q", c.Method, c.Path, c.Header.Get("Authorization"))
		}
	}
}

func TestBridgeMemberMakesAnotherDataset(t *testing.T) {
	s := newBridgeSpace(t)
	// The same recipe without the member.
	without := strings.Replace(string(mustRead(t, s.recipe)), `"bridge": {"endpoint": "`+s.b.URL+`/v1"},`, "", 1)
	s.write(without)
	s.mustRun(4)
	models := s.f.count()
	s.write(withBridge(without, s.b.URL))
	_, err := s.runBridge(4)
	if err == nil || !strings.Contains(err.Error(), "another recipe's") {
		t.Fatalf("error %v", err)
	}
	if s.f.count() != models || s.b.requests != 0 {
		t.Error("a call was made before the refusal")
	}
	// A bridge that is another endpoint is another recipe as well.
	s.write(withBridge(without, s.b.URL+"/other"))
	if _, err := s.runBridge(4); err == nil || !strings.Contains(err.Error(), "another recipe's") {
		t.Fatalf("error %v", err)
	}
}

func mustRead(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func withBridge(recipe, url string) string {
	return strings.Replace(recipe, `"seed": 100,`, `"seed": 100,
  "bridge": {"endpoint": "`+url+`/v1"},`, 1)
}

func TestBridgeHasNothingToDoWithoutTwoAcceptedRecordsOrAnAnswerableOne(t *testing.T) {
	s := newBridgeSpace(t)
	// One record, and an unanswerable one: no answer to rerank, no earlier question to compare with.
	s.edit(`"count": 12`, `"count": 1`)
	summary := s.mustRunBridge(4)
	if summary.BridgeCalls != 0 || summary.BridgeCacheHits != 0 || s.b.requests != 0 {
		t.Errorf("summary %+v, %d bridge requests", summary, s.b.requests)
	}
	got := s.dataset()
	if strings.Contains(got[0], "rerank_score") || strings.Contains(got[0], "nearest_") {
		t.Errorf("data.jsonl %s", got[0])
	}
	if m := manifestOf(t, got[2]); m.Bridge == nil || m.Bridge.Endpoint != s.b.URL+"/v1" || m.Bridge.RerankModel != "" || m.Bridge.EmbedModel != "" {
		t.Errorf("manifest bridge %+v", m.Bridge)
	}
	// The judge reads it as well.
	s.mustJudge()
}

func TestJudgeCarriesTheBridgeSignalsThrough(t *testing.T) {
	s := newBridgeSpace(t)
	fixedScenario(s.qaSpace)
	s.mustRunBridge(4)
	input := s.dataset()
	// The judge turns one answerable record and one unanswerable one down.
	answerable, unanswerable := s.kinds()
	var rejectedAnswerable, rejectedUnanswerable int
	for _, i := range answerable {
		if strings.Contains(input[0], fmt.Sprintf(`{"index":%d,`, i)) {
			rejectedAnswerable = i
			break
		}
	}
	for _, i := range unanswerable {
		if strings.Contains(input[0], fmt.Sprintf(`{"index":%d,`, i)) {
			rejectedUnanswerable = i
		}
	}
	s.sc.setJudge(func(index int, document string, a asked) (string, string) {
		switch {
		case index == rejectedAnswerable:
			return `{"reason":"r","supported":false}`, "stop"
		case index == rejectedUnanswerable:
			return `{"reason":"r","answers":true}`, "stop"
		}
		return "", ""
	})
	bridgeJobs := s.b.count()
	summary := s.mustJudge()
	if summary.Rejected != 2 || summary.Accepted != 8 {
		t.Fatalf("summary %+v", summary)
	}
	if s.b.count() != bridgeJobs {
		t.Error("the judge pass called the bridge")
	}
	judged := files(t, s.judged)
	kept := map[string]bool{}
	for line := range strings.SplitSeq(strings.TrimSuffix(input[0], "\n"), "\n") {
		kept[line] = true
	}
	var carried int
	for line := range strings.SplitSeq(strings.TrimSuffix(judged[0], "\n"), "\n") {
		if !kept[line] {
			t.Errorf("a line of the judged data is not a line of the input: %s", line)
		}
		carried++
	}
	if carried != 8 {
		t.Errorf("%d lines carried over", carried)
	}
	// The kept records keep their numbers; the two rejects are the input's lines, numbers included.
	for _, r := range decodeLines[dataset.Reject](t, judged[1]) {
		if r.Filter == "judge" && !kept[r.Raw] {
			t.Errorf("the judge's reject of record %d does not hold the input's line: %s", r.Index, r.Raw)
		}
	}
	if !strings.Contains(judged[0], `"rerank_score":`) || !strings.Contains(judged[0], `"nearest_similarity":`) {
		t.Error("the judged dataset has lost the signals")
	}
	in, out := manifestOf(t, input[2]), manifestOf(t, judged[2])
	if in.Bridge == nil || out.Bridge == nil || *in.Bridge != *out.Bridge {
		t.Errorf("the judged manifest's bridge %+v, the input's %+v", out.Bridge, in.Bridge)
	}
}

func TestJudgeRefusesSignalsThatAreNotWhatARunWrites(t *testing.T) {
	scoreMember := regexp.MustCompile(`,"rerank_score":[0-9.]+`)
	nearest := regexp.MustCompile(`,"nearest_similarity":[-0-9.e]+,"nearest_index":\d+`)
	cases := []struct {
		name string
		file string
		edit func(s *bridgeSpace, text string) string
	}{
		{"a rerank score that is gone", "data.jsonl", func(s *bridgeSpace, text string) string {
			return scoreMember.ReplaceAllString(text, "")
		}},
		{"a rerank score on an unanswerable record", "data.jsonl", func(s *bridgeSpace, text string) string {
			return strings.Replace(text, `"question":"QUESTION-TEXT 0?"`, `"question":"QUESTION-TEXT 0?","rerank_score":0.5`, 1)
		}},
		{"a rerank score written another way", "data.jsonl", func(s *bridgeSpace, text string) string {
			return strings.Replace(text, `"rerank_score":0.3125`, `"rerank_score":0.31250`, 1)
		}},
		{"a nearest question on the first record", "data.jsonl", func(s *bridgeSpace, text string) string {
			return strings.Replace(text, `"question":"QUESTION-TEXT 0?"`, `"question":"QUESTION-TEXT 0?","nearest_similarity":0.5,"nearest_index":0`, 1)
		}},
		{"a later record without one", "data.jsonl", func(s *bridgeSpace, text string) string {
			return nearest.ReplaceAllString(text, "")
		}},
		{"a nearest question that is a later record", "data.jsonl", func(s *bridgeSpace, text string) string {
			return strings.Replace(text, `"nearest_index":0`, `"nearest_index":9`, 1)
		}},
		{"a nearest question that is a rejected record", "data.jsonl", func(s *bridgeSpace, text string) string {
			return strings.Replace(text, `"nearest_index":0`, `"nearest_index":2`, 1)
		}},
		{"a nearest index without its similarity", "data.jsonl", func(s *bridgeSpace, text string) string {
			return strings.Replace(text, `"nearest_similarity":`, `"nearest_similarit":`, 1)
		}},
		{"a manifest that names no rerank model", "manifest.json", func(s *bridgeSpace, text string) string {
			return strings.Replace(text, `"rerank_model": "rerank-model-1"`, `"rerank_model": ""`, 1)
		}},
		{"a manifest of another bridge", "manifest.json", func(s *bridgeSpace, text string) string {
			return strings.Replace(text, `"endpoint": "`+s.b.URL+`/v1"`, `"endpoint": "`+s.b.URL+`/v2"`, 1)
		}},
		{"a manifest without a bridge", "manifest.json", func(s *bridgeSpace, text string) string {
			return regexp.MustCompile(`(?s)  "bridge": \{.*?\n  \},\n`).ReplaceAllString(text, "")
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newBridgeSpace(t)
			fixedScenario(s.qaSpace)
			s.mustRunBridge(4)
			// The first line of the data has record 0, unanswerable and first.
			s.rewrite(tc.file, func(text string) string { return tc.edit(s, text) })
			judgedBefore := s.f.judged()
			_, err := s.judge(recipe.JudgeOverride{})
			if err == nil || !strings.Contains(err.Error(), "input directory") {
				t.Fatalf("error %v", err)
			}
			if s.f.judged() != judgedBefore {
				t.Error("a call was made before the refusal")
			}
			quiet(t, "the error", err.Error())
		})
	}
}

// signalsOf is the numbers at the end of a line, from the first of them to the closing brace.
func signalsOf(line string) string {
	at := len(line)
	for _, member := range []string{`,"rerank_score":`, `,"nearest_similarity":`} {
		if i := strings.Index(line, member); i >= 0 {
			at = min(at, i)
		}
	}
	if at == len(line) {
		return ""
	}
	return line[at : len(line)-1]
}

func TestBridgeNumbersAreThoseFixedHere(t *testing.T) {
	s := newBridgeSpace(t)
	fixedScenario(s.qaSpace)
	s.mustRunBridge(4)
	// Written down from the vectors by hand (cos 0.9 is 0.62161): a change of summation order or of number format shows here.
	want := map[int]string{
		0:  ``,
		1:  `,"nearest_similarity":0.62161,"nearest_index":0`,
		3:  `,"rerank_score":0.3125,"nearest_similarity":-0.22720190266000007,"nearest_index":1`,
		4:  `,"nearest_similarity":0.621609600976,"nearest_index":3`,
		5:  `,"nearest_similarity":0.6216095749680001,"nearest_index":4`,
		6:  `,"rerank_score":0.6125,"nearest_similarity":0.634693,"nearest_index":0`,
		7:  `,"nearest_similarity":0.999859,"nearest_index":0`,
		8:  `,"rerank_score":0.8125,"nearest_similarity":0.999858638546,"nearest_index":1`,
		9:  `,"nearest_similarity":0.634692899368,"nearest_index":3`,
		10: `,"rerank_score":0.0125,"nearest_similarity":0.9998581122,"nearest_index":3`,
	}
	for _, line := range strings.Split(strings.TrimSuffix(s.dataset()[0], "\n"), "\n") {
		var head struct {
			Index int `json:"index"`
		}
		json.Unmarshal([]byte(line), &head)
		if got := signalsOf(line); got != want[head.Index] {
			t.Errorf("record %d: numbers %q, want %q", head.Index, got, want[head.Index])
		}
	}
}

func TestBridgeCacheKeyHasNoToken(t *testing.T) {
	s := newBridgeSpace(t)
	s.mustRunBridge(4)
	jobs := s.b.count()
	// Another token, at the bridge and in the environment: the results are the same results.
	t.Setenv(bridge.TokenEnv, "tok-another-0000-another-0000-another")
	s.b.set(func(b *fakeBridge) { b.token = "tok-another-0000-another-0000-another" })
	summary, err := s.runInto(context.Background(), filepath.Join(filepath.Dir(s.out), "other"), s.cache, 4)
	if err != nil || summary.BridgeCalls != 0 || s.b.count() != jobs {
		t.Fatalf("summary %+v, error %v, %d new jobs", summary, err, s.b.count()-jobs)
	}
}

func TestJudgeNeedsNoToken(t *testing.T) {
	s := newBridgeSpace(t)
	s.mustRunBridge(4)
	t.Setenv(bridge.TokenEnv, "")
	if _, err := s.judge(recipe.JudgeOverride{}); err != nil {
		t.Fatal(err)
	}
}

func TestBridgeWithOneAnsweredRecordRerankedAndNotEmbedded(t *testing.T) {
	s := newBridgeSpace(t)
	s.edit(`"count": 12`, `"count": 1`)
	s.edit(`"share": 0.5`, `"share": 0`)
	summary := s.mustRunBridge(4)
	if summary.Accepted != 1 || summary.BridgeCalls != 1 {
		t.Fatalf("summary %+v", summary)
	}
	for _, post := range s.b.posted() {
		if post.Task != "rerank" {
			t.Errorf("a %s job for one record", post.Task)
		}
	}
	data := s.dataset()
	if !strings.Contains(data[0], `"rerank_score":`) || strings.Contains(data[0], "nearest_") {
		t.Errorf("data.jsonl %s", data[0])
	}
	if m := manifestOf(t, data[2]); m.Bridge == nil || m.Bridge.RerankModel != "rerank-model-1" || m.Bridge.EmbedModel != "" {
		t.Errorf("manifest bridge %+v", m.Bridge)
	}
	s.mustJudge()
}

func TestBridgeResultFromTheCacheThatDoesNotFitIsRefused(t *testing.T) {
	s := newBridgeSpace(t)
	fixedScenario(s.qaSpace)
	store, err := cache.Open(s.cache)
	if err != nil {
		t.Fatal(err)
	}
	// The result stored for record 3's answer against its document ranks nothing.
	request, err := bridge.NewRerank(answerOf(3), []string{qaDocuments[0].Text})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.Put(cache.Key(s.b.URL+"/v1", "bridge rerank", request.Input), cache.Entry{Content: `{"model":"m","rankings":[]}`, FinishReason: "result"}); err != nil {
		t.Fatal(err)
	}
	store.Close()
	_, err = s.runBridge(1)
	if err == nil || !strings.Contains(err.Error(), "bridge rerank: the result does not rank exactly the documents sent (the result came from the cache)") {
		t.Fatalf("error %v", err)
	}
	for _, text := range []string{marker, questionText, answerText} {
		if strings.Contains(err.Error(), text) {
			t.Errorf("the error holds %q: %v", text, err)
		}
	}
	if names := s.outNames(); len(names) != 0 {
		t.Errorf("the output directory holds %v", names)
	}
}

func TestBridgeJobIsCancelledWhenItsPollFails(t *testing.T) {
	s := newBridgeSpace(t)
	// A status the protocol does not have: the run stops, and the job that may still be running is dropped.
	s.b.set(func(b *fakeBridge) {
		b.outcome = func(n int, task string) (string, string) { return "paused", "" }
	})
	_, err := s.runBridge(1)
	if err == nil || !strings.Contains(err.Error(), "the job has an unknown status") {
		t.Fatalf("error %v", err)
	}
	if len(s.b.cancelled()) == 0 {
		t.Error("the job was not cancelled")
	}
}

func TestBridgeTokenEchoedByTheBridgeIsNowhereInTheOutputs(t *testing.T) {
	// Nothing the tool prints or writes holds the token, whatever a bridge repeats of what it was sent.
	nowhere := func(t *testing.T, s *bridgeSpace, printed ...string) {
		t.Helper()
		for _, text := range printed {
			if strings.Contains(text, testToken) {
				t.Errorf("the token is in %q", text)
			}
		}
		for path, text := range walk(t, filepath.Dir(s.recipe)) {
			if strings.Contains(text, testToken) {
				t.Errorf("%s holds the token", path)
			}
		}
	}
	t.Run("as an HTTP error code", func(t *testing.T) {
		s := newBridgeSpace(t)
		s.b.set(func(b *fakeBridge) {
			b.submit = func(int, string) (int, string, string) { return http.StatusServiceUnavailable, "1", testToken }
		})
		_, err := s.runBridge(4)
		if err == nil || !strings.Contains(err.Error(), "HTTP 503 (an unknown error code)") {
			t.Fatalf("error %v", err)
		}
		nowhere(t, s, err.Error())
	})
	t.Run("as a job's error code", func(t *testing.T) {
		s := newBridgeSpace(t)
		s.b.set(func(b *fakeBridge) {
			b.outcome = func(int, string) (string, string) { return "failed", testToken }
		})
		_, err := s.runBridge(4)
		if err == nil || !strings.Contains(err.Error(), "job failed (an unknown error code)") {
			t.Fatalf("error %v", err)
		}
		nowhere(t, s, err.Error())
	})
	t.Run("as the model's name", func(t *testing.T) {
		s := newBridgeSpace(t)
		s.b.set(func(b *fakeBridge) { b.model = func(task string, n int) string { return "model-" + testToken } })
		_, err := s.runBridge(4)
		if err == nil || !strings.Contains(err.Error(), "the result holds a text it must not") {
			t.Fatalf("error %v", err)
		}
		nowhere(t, s, err.Error())
		// Nothing of the refused result was stored.
		if len(s.entries()) != 12 {
			t.Errorf("%d cache entries, want the 12 model replies", len(s.entries()))
		}
	})
	t.Run("in a member the result should not have", func(t *testing.T) {
		s := newBridgeSpace(t)
		s.b.set(func(b *fakeBridge) { b.echo = "Bearer " + testToken })
		summary := s.mustRunBridge(4)
		nowhere(t, s, fmt.Sprintf("%+v", summary))
		// The stored results are what was checked, written by the tool.
		for path, text := range walk(t, s.cache) {
			if strings.Contains(text, `"echo"`) || strings.Contains(text, "Bearer") {
				t.Errorf("%s holds what the bridge added", path)
			}
		}
		// And a rerun from that cache says the same.
		first := s.dataset()
		s.mustRunBridge(1)
		if s.dataset() != first {
			t.Error("the rerun changed the dataset")
		}
	})
}

func TestBridgeInvalidEmbeddingsAreNotCachedAndTheRerunAsksAgain(t *testing.T) {
	cases := map[string]func(text string) []float64{
		"vectors that are not of unit length": func(text string) []float64 { return pad(2) },
		"a zero vector":                       func(text string) []float64 { return pad() },
		"vectors shorter than the dimensions": func(text string) []float64 { return []float64{1, 0} },
		"vectors longer than the dimensions":  func(text string) []float64 { return []float64{1, 0, 0, 0} },
		"components that overflow":            func(text string) []float64 { return pad(1e300, 1e300) },
	}
	for name, bad := range cases {
		t.Run(name, func(t *testing.T) {
			s := newBridgeSpace(t)
			fixedScenario(s.qaSpace)
			s.b.set(func(b *fakeBridge) { b.embed = bad })
			// One worker: the four rerank jobs are done and cached when the embedding fails.
			_, err := s.runBridge(1)
			if err == nil || !strings.HasPrefix(err.Error(), "bridge embed: the result ") {
				t.Fatalf("error %v", err)
			}
			if names := s.outNames(); len(names) != 0 {
				t.Errorf("the output directory holds %v", names)
			}
			before := len(s.entries())
			if before != 12+4 {
				t.Fatalf("%d cache entries, want the 12 replies and 4 rerank results", before)
			}
			// The bridge is repaired. The cache is as it was: the bad result is not in it, so the embedding is asked for again, and only that.
			s.b.set(func(b *fakeBridge) { b.embed = nil })
			summary, err := s.runBridge(1)
			if err != nil || summary.BridgeCalls != 1 || summary.BridgeCacheHits != 4 || summary.Calls != 0 {
				t.Fatalf("summary %+v, error %v", summary, err)
			}
			if after := len(s.entries()); after != before+1 {
				t.Errorf("%d cache entries after the rerun, want %d", after, before+1)
			}
			if !strings.Contains(s.file("data.jsonl"), `"nearest_similarity":0.62161,`) {
				t.Error("the rerun did not write the similarities")
			}
		})
	}
}

func TestBridgeResultInTheCacheThatIsNotAUnitVectorIsAnError(t *testing.T) {
	s := newBridgeSpace(t)
	fixedScenario(s.qaSpace)
	s.mustRunBridge(1)
	// An entry that is there, whole, and wrong: the tool does not ask again in silence.
	var embedKey string
	for _, post := range s.b.posted() {
		if post.Task == "embed" {
			embedKey = cache.Key(s.b.URL+"/v1", "bridge embed", post.Input)
		}
	}
	path := filepath.Join(s.cache, embedKey[:2], embedKey+".json")
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	store, err := cache.Open(s.cache)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	var post postedJob
	for _, p := range s.b.posted() {
		if p.Task == "embed" {
			post = p
		}
	}
	var in struct {
		Texts []string `json:"texts"`
	}
	json.Unmarshal(post.Input, &in)
	vectors := make([][]float64, len(in.Texts))
	for i := range vectors {
		vectors[i] = pad(2)
	}
	content, _ := json.Marshal(map[string]any{"model": "embed-model-1", "dimensions": bridge.EmbedDimensions, "vectors": vectors})
	if _, err := store.Put(embedKey, cache.Entry{Content: string(content), FinishReason: "result"}); err != nil {
		t.Fatal(err)
	}
	jobs := s.b.count()
	other := filepath.Join(filepath.Dir(s.out), "other")
	_, err = s.runInto(context.Background(), other, s.cache, 1)
	if err == nil || !strings.Contains(err.Error(), "bridge embed: the result has a vector that is not of unit length (the result came from the cache)") || s.b.count() != jobs {
		t.Fatalf("error %v, %d new jobs", err, s.b.count()-jobs)
	}
}

func TestBridgeWhitespaceQuestionIsRefusedBeforeAnyJob(t *testing.T) {
	s := newBridgeSpace(t)
	s.sc.setGenerate(func(index int, a asked) (string, string) {
		if index != 5 {
			return "", ""
		}
		// A reply the schema takes (a string of at least one character) and the bridge would answer with HTTP 400.
		if strings.Contains(a.Schema, `"answer"`) {
			return qaReply(" \t ", answerOf(index), quoteOf(mentioned(a.User)[0].Text)), "stop"
		}
		return qaReply(" \t ", "", ""), "stop"
	})
	_, err := s.runBridge(4)
	if err == nil || !strings.Contains(err.Error(), "record 5: embed: the question has no character but whitespace") {
		t.Fatalf("error %v", err)
	}
	// No rerank job went first: nothing is asked of the bridge for a run that cannot finish.
	if s.b.requests != 0 {
		t.Errorf("%d requests reached the bridge", s.b.requests)
	}
	quiet(t, "the error", err.Error())
}

func TestBridgeSimilarityTieAcrossBatchesIsTheEarliestRecord(t *testing.T) {
	s := newBridgeSpace(t)
	s.edit(`"count": 12`, `"count": 70`)
	// Every question has the same vector: every similarity is exactly 1, and the nearest is a tie among all that went before, over three jobs.
	s.b.set(func(b *fakeBridge) { b.embed = func(string) []float64 { return pad(1) } })
	s.mustRunBridge(4)
	lines := decodeLines[signalLine](t, s.file("data.jsonl"))
	if len(lines) != 70 {
		t.Fatalf("%d records", len(lines))
	}
	for _, l := range lines[1:] {
		if l.NearestIndex == nil || *l.NearestIndex != *lines[0].Index || l.NearestSimilarity == nil || *l.NearestSimilarity != 1 {
			t.Fatalf("record %d: nearest %v at %v, want 1 at %d", *l.Index, l.NearestSimilarity, l.NearestIndex, *lines[0].Index)
		}
	}
}

func TestBridgeReplyChangedInTheCacheDuringScoringIsNotPublished(t *testing.T) {
	s := newBridgeSpace(t)
	fixedScenario(s.qaSpace)
	rec := s.load()
	// Record 1 is accepted and unanswerable: its question goes to the embedding, after the rerank jobs.
	_, key, err := keyed(rec.Endpoint, rec.Model.FileSHA256, request(rec, 1))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(s.cache, key[:2], key+".json")
	var original []byte
	restored := false
	s.b.set(func(b *fakeBridge) {
		b.submit = func(n int, task string) (int, string, string) {
			switch {
			case n == 1:
				// While the first job is sent another valid reply takes the place of record 1's.
				original, _ = os.ReadFile(path)
				os.Remove(path)
				store, err := cache.Open(s.cache)
				if err == nil {
					store.Put(key, cache.Entry{Content: qaReply(questionOf(77), "", ""), FinishReason: "stop"})
					store.Close()
				}
			case task == "embed":
				// And the original is back before the dataset is written.
				os.Remove(path)
				os.WriteFile(path, original, 0o644)
				restored = true
			}
			return 0, "", ""
		}
	})
	_, err = s.runBridge(1)
	if err == nil || !strings.Contains(err.Error(), "record 1: its reply in the cache changed during the run") {
		t.Fatalf("error %v", err)
	}
	if restored {
		t.Error("the run went on to the embedding job with a reply it had not judged")
	}
	if names := s.outNames(); len(names) != 0 {
		t.Errorf("the output directory holds %v", names)
	}
}

func TestBridgeRunThatIsCancelledWhilePreparingStopsAtOnce(t *testing.T) {
	s := newBridgeSpace(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	// Before any call: the documents are not all gone through first.
	_, err := s.runInto(ctx, s.out, s.cache, 4)
	if err == nil || !strings.Contains(err.Error(), "interrupted") || s.f.count() != 0 || s.b.requests != 0 {
		t.Fatalf("error %v, %d model calls, %d bridge requests", err, s.f.count(), s.b.requests)
	}
	// And in the stage that prepares the inputs from the replies.
	rec := s.load()
	store, err := cache.Open(s.cache)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	keys, _, err := fetch(context.Background(), rec, store, fastClient(), 1)
	if err != nil {
		t.Fatal(err)
	}
	client, err := bridge.New(rec.Bridge.Endpoint, testToken, quickTiming)
	if err != nil {
		t.Fatal(err)
	}
	stage := &signalStage{rec: rec, client: client, store: store, keys: keys, parallel: 1, count: &tally{}}
	if _, _, err := stage.compute(ctx, []int{0, 1, 2, 3}); !errors.Is(err, errInterruptedWrite) || s.b.requests != 0 {
		t.Errorf("error %v, %d bridge requests", err, s.b.requests)
	}
}

func TestBridgeTokenThatIsTheNumbersOfAnEmbeddingIsNeverStored(t *testing.T) {
	// A token is any printable text, so it can be the very digits a vector is stored as. The vector is valid; the bridge repeats the token in it.
	component := "0.051031"
	numeric := strings.Repeat(component+",", 5) + component
	s := newBridgeSpace(t)
	t.Setenv(bridge.TokenEnv, numeric)
	fixedScenario(s.qaSpace)
	s.b.set(func(b *fakeBridge) {
		b.token = numeric
		b.embed = func(string) []float64 {
			v := make([]float64, bridge.EmbedDimensions)
			for i := range v {
				v[i] = 0.051031
			}
			return v
		}
	})
	_, err := s.runBridge(1)
	if err == nil || !strings.HasPrefix(err.Error(), "bridge embed: the result ") {
		t.Fatalf("error %v", err)
	}
	for path, text := range walk(t, filepath.Dir(s.recipe)) {
		if strings.Contains(text, numeric) {
			t.Errorf("%s holds the token", path)
		}
	}
	if strings.Contains(err.Error(), numeric) {
		t.Errorf("the error holds the token: %v", err)
	}
	// The four rerank results are stored; the embedding is not.
	if len(s.entries()) != 12+4 {
		t.Errorf("%d cache entries", len(s.entries()))
	}
}

func TestBridgeEmbeddingsOfAnotherNumberOfDimensionsAreRefusedFreshAndCached(t *testing.T) {
	s := newBridgeSpace(t)
	fixedScenario(s.qaSpace)
	// Unit vectors of three components that say they have three: well formed, and not protocol v1's.
	s.b.set(func(b *fakeBridge) {
		b.embed = func(string) []float64 { return []float64{1, 0, 0} }
		b.dims = 3
	})
	_, err := s.runBridge(1)
	if err == nil || err.Error() != "bridge embed: the result is not of the dimensions protocol v1 gives" {
		t.Fatalf("a fresh result: %v", err)
	}
	before := len(s.entries())
	if before != 12+4 {
		t.Fatalf("%d cache entries: the refused result was stored", before)
	}
	// The bridge is repaired: the same cache resumes, and asks for the embedding only.
	s.b.set(func(b *fakeBridge) { b.embed, b.dims = nil, 0 })
	summary, err := s.runBridge(1)
	if err != nil || summary.BridgeCalls != 1 || summary.BridgeCacheHits != 4 || len(s.entries()) != before+1 {
		t.Fatalf("summary %+v, error %v, %d cache entries", summary, err, len(s.entries()))
	}
	// A result of another size that is in the cache is an error too, and is not asked for again in silence.
	var embedKey string
	var in struct {
		Texts []string `json:"texts"`
	}
	for _, post := range s.b.posted() {
		if post.Task == "embed" {
			embedKey = cache.Key(s.b.URL+"/v1", "bridge embed", post.Input)
			json.Unmarshal(post.Input, &in)
		}
	}
	path := filepath.Join(s.cache, embedKey[:2], embedKey+".json")
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	vectors := make([][]float64, len(in.Texts))
	for i := range vectors {
		vectors[i] = []float64{1, 0, 0}
	}
	content, _ := json.Marshal(map[string]any{"model": "embed-model-1", "dimensions": 3, "vectors": vectors})
	store, err := cache.Open(s.cache)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.Put(embedKey, cache.Entry{Content: string(content), FinishReason: "result"}); err != nil {
		t.Fatal(err)
	}
	store.Close()
	jobs := s.b.count()
	_, err = s.runInto(context.Background(), filepath.Join(filepath.Dir(s.out), "other"), s.cache, 1)
	if err == nil || !strings.Contains(err.Error(), "the result is not of the dimensions protocol v1 gives (the result came from the cache)") || s.b.count() != jobs {
		t.Fatalf("a cached result: %v, %d new jobs", err, s.b.count()-jobs)
	}
}

func TestBridgeReplyThatDiffersOnlyByWhereItsBytesAreSplitIsNotTheSameReply(t *testing.T) {
	s := newBridgeSpace(t)
	// Record 4's reply is a stop whose content is not JSON, and starts with a NUL: the schema filter rejects it.
	s.sc.setGenerate(func(index int, a asked) (string, string) {
		if index == 4 {
			return "\x00X", "stop"
		}
		return "", ""
	})
	rec := s.load()
	_, key, err := keyed(rec.Endpoint, rec.Model.FileSHA256, request(rec, 4))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(s.cache, key[:2], key+".json")
	s.b.set(func(b *fakeBridge) {
		b.submit = func(n int, task string) (int, string, string) {
			if n == 1 {
				// The same bytes in the same order, cut elsewhere: the NUL now ends the finish reason, which the complete filter would reject.
				os.Remove(path)
				store, err := cache.Open(s.cache)
				if err == nil {
					store.Put(key, cache.Entry{Content: "X", FinishReason: "stop\x00"})
					store.Close()
				}
			}
			return 0, "", ""
		}
	})
	_, err = s.runBridge(1)
	if err == nil || !strings.Contains(err.Error(), "record 4: its reply in the cache changed during the run") {
		t.Fatalf("error %v", err)
	}
	if names := s.outNames(); len(names) != 0 {
		t.Errorf("the output directory holds %v", names)
	}
	// The digests of the two differ, and are of the fields and not of what they are joined with.
	a, b := digest(cache.Entry{Content: "\x00X", FinishReason: "stop"}), digest(cache.Entry{Content: "X", FinishReason: "stop\x00"})
	if a == b {
		t.Error("two replies with the same bytes cut elsewhere have the same digest")
	}
}

// countdown is a context that is live for a number of looks at it, and cancelled after: it shows how far a loop goes on once it should have stopped.
type countdown struct {
	context.Context
	left  int
	looks int
}

func (c *countdown) Err() error {
	c.looks++
	if c.left > 0 {
		c.left--
		return nil
	}
	return context.Canceled
}

func TestBridgePreparationStopsAtTheFirstLookAfterTheCancel(t *testing.T) {
	s := newBridgeSpace(t)
	rec := s.load()
	// Cancelled after three records of the documents: the fourth look ends it, and the rest of the twelve are not gone through.
	ctx := &countdown{Context: context.Background(), left: 3}
	if err := checkDocuments(ctx, rec); !errors.Is(err, errInterruptedEarly) || ctx.looks != 4 {
		t.Errorf("documents: error %v after %d looks, want the fourth to end it", err, ctx.looks)
	}
	// The same for the replies: it goes through accepted records until the context says stop.
	store, err := cache.Open(s.cache)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	keys, _, err := fetch(context.Background(), rec, store, fastClient(), 1)
	if err != nil {
		t.Fatal(err)
	}
	client, err := bridge.New(rec.Bridge.Endpoint, testToken, quickTiming)
	if err != nil {
		t.Fatal(err)
	}
	sums := make([][32]byte, len(keys))
	for i, key := range keys {
		entry, _, _ := store.Get(key)
		sums[i] = digest(entry)
	}
	stage := &signalStage{rec: rec, client: client, store: store, keys: keys, sums: sums, parallel: 1, count: &tally{}}
	every := make([]int, len(keys))
	for i := range every {
		every[i] = i
	}
	ctx = &countdown{Context: context.Background(), left: 2}
	if _, _, err := stage.compute(ctx, every); !errors.Is(err, errInterruptedWrite) || ctx.looks != 3 {
		t.Errorf("replies: error %v after %d looks, want the third to end it", err, ctx.looks)
	}
	if s.b.requests != 0 {
		t.Errorf("%d bridge requests", s.b.requests)
	}
}

func TestJudgeRefusesABridgeModelNameTheRunWouldNotHaveStored(t *testing.T) {
	for name, model := range map[string]string{
		"a name of 129 bytes":                 strings.Repeat("m", 129),
		"a name with a space":                 "two words",
		"a name with a character":             "model<1>",
		"a name that starts with a separator": "-model",
	} {
		t.Run(name, func(t *testing.T) {
			s := newBridgeSpace(t)
			s.mustRunBridge(4)
			s.rewrite("manifest.json", func(text string) string {
				return strings.Replace(text, `"embed_model": "embed-model-1"`, `"embed_model": "`+model+`"`, 1)
			})
			_, err := s.judge(recipe.JudgeOverride{})
			if err == nil || !strings.Contains(err.Error(), "is not a datagen manifest") || s.f.judged() != 0 {
				t.Fatalf("error %v", err)
			}
		})
	}
	// A name the run would store is read.
	s := newBridgeSpace(t)
	s.b.set(func(b *fakeBridge) { b.model = func(task string, n int) string { return "BAAI/bge-small-en-v1.5" } })
	s.mustRunBridge(4)
	s.mustJudge()
}

func TestBridgeRunStoresTheDocumentsPassageToo(t *testing.T) {
	s := newBridgeSpace(t)
	s.copyLoosely()
	if summary := s.mustRunBridge(4); summary.Records != 12 || summary.Accepted != 12 || summary.Rejected != 0 {
		t.Fatalf("summary %+v, want 12 records accepted", summary)
	}
	got := s.dataset()
	var lines []qaLine
	for _, line := range decodeLines[signalLine](t, got[0]) {
		// The writer with the signals stores the passage as the other does, and scores the record.
		if *line.Answerable && line.RerankScore == nil {
			t.Errorf("record %d has no rerank score", *line.Index)
		}
		lines = append(lines, line.qaLine)
	}
	s.wantPassages(lines)
	s.wantJudgedAsWritten()
}
