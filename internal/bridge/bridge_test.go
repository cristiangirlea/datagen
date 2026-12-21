package bridge

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

const (
	token    = "tok-Zq81mXv30pLsd9TR-eK4bW7yH2cN6xJ5q"
	jobOne   = "00000000000000000000000000000001"
	leakText = "FREE-TEXT-OF-THE-BRIDGE"
	// What a request's input says that must stay out of every error.
	secretText = "SECRET-DOCUMENT-TEXT"
)

var quick = Timing{JobTimeout: time.Second, Deadline: 5 * time.Second, Poll: time.Millisecond, Retries: 2, RetryUnit: time.Millisecond}

// script is a bridge whose every answer a test decides.
type script struct {
	mu sync.Mutex
	// Each handler gets the request's method and path and answers; a nil one is a 404.
	post   func(n int, body []byte) (status int, header http.Header, body2 string)
	get    func(n int, id string) (status int, header http.Header, body string)
	cancel func(id string)
	// seen is every request, "METHOD path".
	seen []string
	// headers are those of every request.
	headers []http.Header
	posts   int
	gets    int
}

func (sc *script) server(t *testing.T) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(sc.handler())
	t.Cleanup(srv.Close)
	return srv
}

func (sc *script) handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(io.LimitReader(r.Body, 1<<20))
		sc.mu.Lock()
		sc.seen = append(sc.seen, r.Method+" "+r.URL.Path)
		sc.headers = append(sc.headers, r.Header.Clone())
		var status int
		var header http.Header
		var out string
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/jobs":
			sc.posts++
			if sc.post != nil {
				status, header, out = sc.post(sc.posts, body)
			}
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/cancel"):
			if sc.cancel != nil {
				// Without the lock: a test's clock can stand still while another request waits for it.
				sc.mu.Unlock()
				sc.cancel(strings.TrimSuffix(strings.TrimPrefix(r.URL.Path, "/v1/jobs/"), "/cancel"))
				sc.mu.Lock()
			}
			status, out = 200, `{}`
		case r.Method == http.MethodGet && strings.HasPrefix(r.URL.Path, "/v1/jobs/"):
			sc.gets++
			if sc.get != nil {
				status, header, out = sc.get(sc.gets, strings.TrimPrefix(r.URL.Path, "/v1/jobs/"))
			}
		}
		sc.mu.Unlock()
		maps.Copy(w.Header(), header)
		if status == 0 {
			status, out = 404, `{"error":{"code":"not_found","message":"`+leakText+`"}}`
		}
		w.WriteHeader(status)
		io.WriteString(w, out)
	})
}

// pipes is a listener whose connections are in memory.
type pipes struct {
	conns  chan net.Conn
	closed chan struct{}
	once   sync.Once
}

func (p *pipes) Accept() (net.Conn, error) {
	select {
	case conn := <-p.conns:
		return conn, nil
	case <-p.closed:
		return nil, net.ErrClosed
	}
}

func (p *pipes) Close() error {
	p.once.Do(func() { close(p.closed) })
	return nil
}

func (p *pipes) Addr() net.Addr { return &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1)} }

func (p *pipes) dial(ctx context.Context, _, _ string) (net.Conn, error) {
	near, far := net.Pipe()
	select {
	case p.conns <- far:
		return near, nil
	case <-p.closed:
		return nil, &net.OpError{Op: "dial", Err: net.ErrClosed}
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// piped is a client and its bridge for a test of a deadline, to be called in a synctest bubble: connections in memory and a clock that moves only when everything waits, so the machine's speed decides nothing.
func piped(t *testing.T, bridge http.Handler, timing Timing) (*Client, *pipes) {
	t.Helper()
	c, err := New("http://127.0.0.1/v1", token, timing)
	if err != nil {
		t.Fatal(err)
	}
	p := &pipes{conns: make(chan net.Conn), closed: make(chan struct{})}
	c.http.Transport.(*http.Transport).DialContext = p.dial
	srv := &http.Server{Handler: bridge}
	go srv.Serve(p)
	t.Cleanup(func() {
		srv.Close()
		// On the fake clock, for a handler still in a sleep of its own: a bubble ends only when nothing in it runs.
		time.Sleep(time.Minute)
	})
	return c, p
}

func jobText(id, task, status, result, errCode string) string {
	if result == "" {
		result = "null"
	}
	errText := "null"
	if errCode != "" {
		errText = fmt.Sprintf(`{"code":%q,"message":%q}`, errCode, leakText+" "+secretText)
	}
	return fmt.Sprintf(`{"id":%q,"task":%q,"status":%q,"timeout_ms":1000,"result":%s,"error":%s,"progress":null}`, id, task, status, result, errText)
}

func client(t *testing.T, srv *httptest.Server, timing Timing) *Client {
	t.Helper()
	c, err := New(srv.URL+"/v1", token, timing)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func rerankRequest(t *testing.T) Request {
	t.Helper()
	r, err := NewRerank("the query", []string{"the document " + secretText})
	if err != nil {
		t.Fatal(err)
	}
	return r
}

const rerankResult = `{"model":"reranker-1","rankings":[{"index":0,"score":0.25}]}`

// accepted answers a POST with a queued job and a GET with the job succeeded after `runs` looks.
func accepted(task, result string, runs int) *script {
	return &script{
		post: func(n int, body []byte) (int, http.Header, string) {
			return 202, nil, jobText(jobOne, task, "queued", "", "")
		},
		get: func(n int, id string) (int, http.Header, string) {
			if n <= runs {
				return 200, nil, jobText(id, task, "running", "", "")
			}
			return 200, nil, jobText(id, task, "succeeded", result, "")
		},
	}
}

func TestJobIsSubmittedPolledAndItsResultReturned(t *testing.T) {
	sc := accepted(TaskRerank, rerankResult, 2)
	srv := sc.server(t)
	got, err := client(t, srv, quick).Do(context.Background(), rerankRequest(t))
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != rerankResult {
		t.Errorf("result %s", got)
	}
	if want := []string{"POST /v1/jobs", "GET /v1/jobs/" + jobOne, "GET /v1/jobs/" + jobOne, "GET /v1/jobs/" + jobOne}; strings.Join(sc.seen, ",") != strings.Join(want, ",") {
		t.Errorf("requests %v, want %v", sc.seen, want)
	}
	for _, h := range sc.headers {
		if h.Get("Authorization") != "Bearer "+token {
			t.Errorf("Authorization %q", h.Get("Authorization"))
		}
	}
	post := sc.headers[0]
	if post.Get("Content-Type") != "application/json" || post.Get("Content-Length") == "" || len(post.Values("Transfer-Encoding")) != 0 {
		t.Errorf("a POST must have a JSON type and a length and not be chunked: %v", post)
	}
}

func TestSubmittedJobsBody(t *testing.T) {
	var body []byte
	sc := accepted(TaskRerank, rerankResult, 0)
	post := sc.post
	sc.post = func(n int, b []byte) (int, http.Header, string) {
		body = b
		return post(n, b)
	}
	if _, err := client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t)); err != nil {
		t.Fatal(err)
	}
	var sent struct {
		Task      string          `json:"task"`
		Input     json.RawMessage `json:"input"`
		TimeoutMS int             `json:"timeout_ms"`
	}
	if err := json.Unmarshal(body, &sent); err != nil {
		t.Fatal(err)
	}
	if sent.Task != "rerank" || sent.TimeoutMS != 1000 || string(sent.Input) != `{"query":"the query","documents":["the document `+secretText+`"]}` {
		t.Errorf("body %s", body)
	}
}

func TestEveryEndStateThatIsNotSuccessIsAnErrorNamingTheTaskAndTheStatus(t *testing.T) {
	for _, tc := range []struct{ status, code, want string }{
		{"failed", "task_failed", "bridge rerank: job failed (task_failed)"},
		{"failed", "result_too_large", "bridge rerank: job failed (result_too_large)"},
		{"timed_out", "deadline_exceeded", "bridge rerank: job timed_out (deadline_exceeded)"},
		{"cancelled", "", "bridge rerank: job cancelled"},
		// A code that is not one of the protocol's is not repeated, whatever it looks like: not the token, not a word of an answer.
		{"failed", "has spaces and " + secretText, "bridge rerank: job failed (an unknown error code)"},
		{"failed", token, "bridge rerank: job failed (an unknown error code)"},
		{"failed", "Yes", "bridge rerank: job failed (an unknown error code)"},
	} {
		t.Run(tc.status+tc.code, func(t *testing.T) {
			sc := &script{
				post: func(n int, b []byte) (int, http.Header, string) {
					return 202, nil, jobText(jobOne, TaskRerank, "queued", "", "")
				},
				get: func(n int, id string) (int, http.Header, string) {
					return 200, nil, jobText(id, TaskRerank, tc.status, "", tc.code)
				},
			}
			_, err := client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t))
			if err == nil || err.Error() != tc.want {
				t.Fatalf("error %v, want %q", err, tc.want)
			}
		})
	}
}

func TestBusyAndDrainingAreWaitedOutThenFail(t *testing.T) {
	for _, tc := range []struct {
		status int
		code   string
	}{{429, "capacity_exceeded"}, {503, "draining"}} {
		t.Run(fmt.Sprint(tc.status), func(t *testing.T) {
			sc := &script{post: func(n int, b []byte) (int, http.Header, string) {
				return tc.status, http.Header{"Retry-After": {"1"}}, fmt.Sprintf(`{"error":{"code":%q,"message":%q}}`, tc.code, leakText)
			}}
			_, err := client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t))
			want := fmt.Sprintf("bridge rerank: HTTP %d (%s) after 2 retries", tc.status, tc.code)
			if err == nil || err.Error() != want {
				t.Fatalf("error %v, want %q", err, want)
			}
			if sc.posts != 3 {
				t.Errorf("%d posts, want the first and two retries", sc.posts)
			}
		})
	}
}

func TestRetryAfterIsHonouredAndThenTheJobGoesThrough(t *testing.T) {
	sc := accepted(TaskRerank, rerankResult, 0)
	post := sc.post
	var first time.Time
	var gap time.Duration
	sc.post = func(n int, b []byte) (int, http.Header, string) {
		if n == 1 {
			first = time.Now()
			return 429, http.Header{"Retry-After": {"30"}}, `{"error":{"code":"capacity_exceeded","message":"x"}}`
		}
		gap = time.Since(first)
		return post(n, b)
	}
	timing := quick
	// Thirty seconds of Retry-After are thirty of these.
	timing.RetryUnit = 2 * time.Millisecond
	if _, err := client(t, sc.server(t), timing).Do(context.Background(), rerankRequest(t)); err != nil {
		t.Fatal(err)
	}
	if gap < 60*time.Millisecond {
		t.Errorf("the retry came after %v, Retry-After said 30 units of 2ms", gap)
	}
}

func TestRetryAfterThatIsNotWholeSecondsIsOneSecond(t *testing.T) {
	for _, value := range []string{"", "0", "-2", "soon", "1.5", "1e3"} {
		if got := retryAfter(http.Header{"Retry-After": {value}}); got != 1 {
			t.Errorf("Retry-After %q gives %d seconds, want 1", value, got)
		}
	}
	// A whole number of seconds is waited for, however long: the caller compares it with the time that is left.
	for value, want := range map[string]time.Duration{"300": 300, "301": 301, "86400": 86400, "999999999": 86400} {
		if got := retryAfter(http.Header{"Retry-After": {value}}); got != want {
			t.Errorf("%s gives %d, want %d", value, got, want)
		}
	}
}

func TestOtherStatusesAreFinal(t *testing.T) {
	for _, tc := range []struct {
		status int
		want   string
	}{
		{401, "bridge rerank: HTTP 401 (unauthorized)"},
		{400, "bridge rerank: HTTP 400 (invalid_request)"},
		// A 5xx that is not the bridge's own refusal, and a 2xx that gave no job, leave the submission's outcome unknown.
		{500, "bridge rerank: HTTP 500; the submission's outcome is unknown"},
		{200, "bridge rerank: HTTP 200; the submission's outcome is unknown"},
	} {
		t.Run(fmt.Sprint(tc.status), func(t *testing.T) {
			code := "unauthorized"
			if tc.status == 400 {
				code = "invalid_request"
			}
			sc := &script{post: func(n int, b []byte) (int, http.Header, string) {
				body := fmt.Sprintf(`{"error":{"code":%q,"message":"%s %s"}}`, code, leakText, token)
				if tc.status == 500 || tc.status == 200 {
					body = "not json " + leakText
				}
				return tc.status, nil, body
			}}
			_, err := client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t))
			if err == nil || err.Error() != tc.want {
				t.Fatalf("error %v, want %q", err, tc.want)
			}
			if sc.posts != 1 {
				t.Errorf("%d posts", sc.posts)
			}
		})
	}
}

func TestRedirectIsRefusedAndTheTokenGoesNowhereElse(t *testing.T) {
	target := &script{post: func(n int, b []byte) (int, http.Header, string) {
		return 202, nil, jobText(jobOne, TaskRerank, "queued", "", "")
	}}
	elsewhere := target.server(t)
	redirecting := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, elsewhere.URL+r.URL.Path, http.StatusTemporaryRedirect)
	}))
	t.Cleanup(redirecting.Close)
	_, err := client(t, redirecting, quick).Do(context.Background(), rerankRequest(t))
	if err == nil || err.Error() != "bridge rerank: HTTP 307 (redirects are not followed)" {
		t.Fatalf("error %v", err)
	}
	if len(target.seen) != 0 {
		t.Errorf("the redirect was followed: %v", target.seen)
	}
}

func TestProxyEnvironmentIsNotUsed(t *testing.T) {
	c, err := New("https://bridge.invalid/v1", token, quick)
	if err != nil {
		t.Fatal(err)
	}
	transport, ok := c.http.Transport.(*http.Transport)
	if !ok || transport.Proxy != nil || !transport.DisableKeepAlives {
		t.Errorf("transport %+v", c.http.Transport)
	}
	if c.http.CheckRedirect == nil {
		t.Error("redirects are followed")
	}
}

func TestJobsThatAreNotTheOneAskedForAreRefused(t *testing.T) {
	other := "00000000000000000000000000000002"
	for _, tc := range []struct {
		name string
		post func(n int, b []byte) (int, http.Header, string)
		get  func(n int, id string) (int, http.Header, string)
		want string
	}{
		{"an id that is not 32 hex characters", func(int, []byte) (int, http.Header, string) {
			return 202, nil, jobText("job-1", TaskRerank, "queued", "", "")
		}, nil, "the job has an id that is not one the bridge gives"},
		{"an id with a capital", func(int, []byte) (int, http.Header, string) {
			return 202, nil, jobText(strings.ToUpper("a"+jobOne[1:]), TaskRerank, "queued", "", "")
		}, nil, "the job has an id that is not one the bridge gives"},
		{"an id that tries to leave the path", func(int, []byte) (int, http.Header, string) {
			return 202, nil, jobText("../"+jobOne, TaskRerank, "queued", "", "")
		}, nil, "the job has an id that is not one the bridge gives"},
		{"an instance prefix is fine but not a long one", func(int, []byte) (int, http.Header, string) {
			return 202, nil, jobText("aaaaaaaaaaaaaaaaaaaa-"+jobOne, TaskRerank, "queued", "", "")
		}, nil, "the job has an id that is not one the bridge gives"},
		{"the task of another job", func(int, []byte) (int, http.Header, string) {
			return 202, nil, jobText(jobOne, TaskEmbed, "queued", "", "")
		}, nil, "the job is of another task than the one submitted"},
		{"a status that does not exist", func(int, []byte) (int, http.Header, string) {
			return 202, nil, jobText(jobOne, TaskRerank, "paused", "", "")
		}, nil, "the job has an unknown status"},
		{"a poll that answers for another job", func(int, []byte) (int, http.Header, string) {
			return 202, nil, jobText(jobOne, TaskRerank, "queued", "", "")
		}, func(n int, id string) (int, http.Header, string) {
			return 200, nil, jobText(other, TaskRerank, "succeeded", rerankResult, "")
		}, "the job is not the one asked for"},
		{"a poll that answers for another task", func(int, []byte) (int, http.Header, string) {
			return 202, nil, jobText(jobOne, TaskRerank, "queued", "", "")
		}, func(n int, id string) (int, http.Header, string) {
			return 200, nil, jobText(id, TaskEmbed, "succeeded", rerankResult, "")
		}, "the job is of another task than the one submitted"},
		{"a success without a result", func(int, []byte) (int, http.Header, string) {
			return 202, nil, jobText(jobOne, TaskRerank, "succeeded", "", "")
		}, nil, "job succeeded without a result"},
		{"a job that is no JSON", func(int, []byte) (int, http.Header, string) {
			return 202, nil, "{" + leakText
		}, nil, "the job is malformed"},
		{"a 200 where the POST is accepted with a 202", func(int, []byte) (int, http.Header, string) {
			return 200, nil, jobText(jobOne, TaskRerank, "queued", "", "")
		}, nil, "HTTP 200"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sc := &script{post: tc.post, get: tc.get}
			_, err := client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t))
			want := "bridge rerank: " + tc.want
			// An answer that was whole and is no job, to a submission, leaves its outcome unknown; a poll's is not a submission.
			if tc.get == nil && !strings.HasPrefix(tc.want, "job succeeded") && !strings.HasPrefix(tc.want, "HTTP") {
				want += " (the response was HTTP 202); the submission's outcome is unknown"
			} else if tc.get == nil && strings.HasPrefix(tc.want, "HTTP") {
				want += "; the submission's outcome is unknown"
			}
			if err == nil || err.Error() != want {
				t.Fatalf("error %v, want %q", err, want)
			}
		})
	}
}

func TestJobIdWithALeadingHyphenIsRefusedWithoutAPoll(t *testing.T) {
	for _, id := range []string{"-" + jobOne, "-a-" + jobOne, "--" + jobOne} {
		sc := &script{post: func(int, []byte) (int, http.Header, string) {
			return 202, nil, jobText(id, TaskRerank, "queued", "", "")
		}}
		_, err := client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t))
		if err == nil || err.Error() != "bridge rerank: the job has an id that is not one the bridge gives (the response was HTTP 202); the submission's outcome is unknown" || sc.gets != 0 {
			t.Errorf("%q: error %v, %d polls", id, err, sc.gets)
		}
	}
}

func TestJobThatIsAlreadyDoneAtSubmissionIsUsed(t *testing.T) {
	sc := &script{post: func(int, []byte) (int, http.Header, string) {
		return 202, nil, jobText(jobOne, TaskRerank, "succeeded", rerankResult, "")
	}}
	if _, err := client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t)); err != nil {
		t.Fatal(err)
	}
	if sc.gets != 0 {
		t.Errorf("%d polls of a finished job", sc.gets)
	}
}

func TestInstanceIdPrefixIsAccepted(t *testing.T) {
	id := "bridge-1-" + jobOne
	sc := accepted(TaskRerank, rerankResult, 0)
	sc.post = func(int, []byte) (int, http.Header, string) {
		return 202, nil, jobText(id, TaskRerank, "queued", "", "")
	}
	if _, err := client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t)); err != nil {
		t.Fatal(err)
	}
}

func TestJobThatDoesNotEndIsCancelledAtTheDeadline(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var cancelled []string
		sc := accepted(TaskRerank, rerankResult, 1<<30)
		sc.cancel = func(id string) { cancelled = append(cancelled, id) }
		timing := quick
		timing.Deadline = 80 * time.Millisecond
		timing.Poll = 5 * time.Millisecond
		start := time.Now()
		c, _ := piped(t, sc.handler(), timing)
		_, err := c.Do(context.Background(), rerankRequest(t))
		if err == nil || err.Error() != "bridge rerank: no result within 80ms (status running); cancel was requested" {
			t.Fatalf("error %v", err)
		}
		if time.Since(start) != timing.Deadline {
			t.Errorf("the job ended after %v", time.Since(start))
		}
		if len(cancelled) != 1 || cancelled[0] != jobOne {
			t.Errorf("cancelled %v", cancelled)
		}
	})
}

func TestStoppingTheRunCancelsTheJobAndReturnsTheContextsError(t *testing.T) {
	var cancelled []string
	sc := accepted(TaskRerank, rerankResult, 1<<30)
	sc.cancel = func(id string) { cancelled = append(cancelled, id) }
	ctx, stop := context.WithCancel(context.Background())
	go func() {
		for {
			sc.mu.Lock()
			polled := sc.gets
			sc.mu.Unlock()
			if polled > 1 {
				stop()
				return
			}
			time.Sleep(time.Millisecond)
		}
	}()
	_, err := client(t, sc.server(t), quick).Do(ctx, rerankRequest(t))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("error %v", err)
	}
	if len(cancelled) != 1 {
		t.Errorf("cancelled %v", cancelled)
	}
}

func TestBridgeThatIsDownOrSlowToAnswerFails(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	url := srv.URL
	srv.Close()
	c, _ := New(url+"/v1", token, quick)
	_, err := c.Do(context.Background(), rerankRequest(t))
	if err == nil || err.Error() != "bridge rerank: connection failed" {
		t.Fatalf("error %v", err)
	}
	// A bridge that takes a request and never answers.
	synctest.Test(t, func(t *testing.T) {
		hold := make(chan struct{})
		t.Cleanup(func() { close(hold) })
		timing := quick
		timing.Deadline = 50 * time.Millisecond
		c, _ := piped(t, http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
			io.Copy(io.Discard, r.Body)
			<-hold
		}), timing)
		_, err := c.Do(context.Background(), rerankRequest(t))
		if err == nil || err.Error() != "bridge rerank: no result within 50ms (the submission's outcome is unknown)" {
			t.Fatalf("error %v", err)
		}
	})
}

func TestResponseBeyondTheCapIsRefused(t *testing.T) {
	sc := &script{post: func(int, []byte) (int, http.Header, string) {
		return 202, nil, strings.Repeat("x", maxResponseBytes+1)
	}}
	_, err := client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t))
	if err == nil || !strings.Contains(err.Error(), "the response is larger than") {
		t.Fatalf("error %v", err)
	}
}

func TestErrorsAndFormattedClientsNeverHoldTheTokenOrTheInput(t *testing.T) {
	sc := &script{post: func(int, []byte) (int, http.Header, string) {
		return 401, nil, fmt.Sprintf(`{"error":{"code":"unauthorized","message":"%s %s"}}`, token, secretText)
	}}
	c := client(t, sc.server(t), quick)
	_, err := c.Do(context.Background(), rerankRequest(t))
	for _, text := range []string{fmt.Sprint(err), fmt.Sprintf("%v %+v %#v", c, c, c), fmt.Sprintf("%+v %#v", *c, *c)} {
		for _, bad := range []string{token, secretText, leakText, "the document"} {
			if strings.Contains(text, bad) {
				t.Errorf("%q holds %q", text, bad)
			}
		}
	}
}

func TestNewRefusesWhatCannotBeSentSafely(t *testing.T) {
	for _, tc := range []struct{ name, endpoint, token string }{
		{"credentials in the URL", "http://user:pass@127.0.0.1:1/v1", token},
		{"a query", "http://127.0.0.1:1/v1?x=1", token},
		{"a fragment", "http://127.0.0.1:1/v1#x", token},
		{"another scheme", "ftp://127.0.0.1/v1", token},
		{"no host", "http:///v1", token},
		{"plain http to another machine", "http://bridge.example.invalid/v1", token},
		{"plain http to an address that is not loopback", "http://192.0.2.7:8090/v1", token},
		{"plain http to a name that only starts like this machine", "http://localhost.example.invalid/v1", token},
		{"an empty token", "http://127.0.0.1:1/v1", ""},
		{"a token of 31 characters", "http://127.0.0.1:1/v1", strings.Repeat("k", 31)},
		{"a token with a space", "http://127.0.0.1:1/v1", "a b"},
		{"a token with a newline", "http://127.0.0.1:1/v1", "ab\ncd"},
		{"a token with a non-ASCII character", "http://127.0.0.1:1/v1", "tokén"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := New(tc.endpoint, tc.token, quick)
			if err == nil {
				t.Fatal("accepted")
			}
			if tc.token != "" && strings.Contains(err.Error(), tc.token) {
				t.Errorf("the error holds the token: %v", err)
			}
		})
	}
	for _, timing := range []Timing{
		{},
		{JobTimeout: 99 * time.Millisecond, Deadline: time.Second, Poll: time.Millisecond, RetryUnit: time.Millisecond},
		{JobTimeout: 301 * time.Second, Deadline: time.Second, Poll: time.Millisecond, RetryUnit: time.Millisecond},
		{JobTimeout: time.Second, Deadline: time.Second, Poll: time.Millisecond, RetryUnit: time.Millisecond, Retries: -1},
	} {
		if _, err := New("http://127.0.0.1:1/v1", token, timing); err == nil {
			t.Errorf("timing %+v accepted", timing)
		}
	}
	for _, endpoint := range []string{"https://bridge.example.invalid/v1/", "http://localhost:8090/v1", "http://LOCALHOST/v1", "http://127.0.0.9:1/v1", "http://[::1]:8090/v1"} {
		if _, err := New(endpoint, token, DefaultTiming()); err != nil {
			t.Errorf("a good endpoint %s: %v", endpoint, err)
		}
	}
}

func TestTokenComesFromTheEnvironmentAlone(t *testing.T) {
	t.Setenv(TokenEnv, "")
	if _, err := TokenFromEnv(); err == nil || !strings.Contains(err.Error(), TokenEnv) {
		t.Errorf("an empty token: %v", err)
	}
	t.Setenv(TokenEnv, token)
	if got, err := TokenFromEnv(); err != nil || got != token {
		t.Errorf("token %q, %v", got, err)
	}
}

func TestInputsAreCheckedAgainstTheLimitsWithoutQuotingThem(t *testing.T) {
	long := strings.Repeat("é", MaxTextChars+1)
	atLimit := strings.Repeat("é", MaxTextChars)
	for _, tc := range []struct {
		name string
		err  func() error
		want string
	}{
		{"a query over the limit", func() error { _, err := NewRerank(long, []string{"d"}); return err }, "the query is longer than the bridge's limit of 8192 characters"},
		{"a document over the limit", func() error { _, err := NewRerank("q", []string{"d", long}); return err }, "document 1 is longer"},
		{"a blank query", func() error { _, err := NewRerank(" \n\t", []string{"d"}); return err }, "the query has no character but whitespace"},
		{"an empty document", func() error { _, err := NewRerank("q", []string{""}); return err }, "document 0 is empty"},
		{"no document", func() error { _, err := NewRerank("q", nil); return err }, "takes 1 to 512 documents"},
		{"too many documents", func() error { _, err := NewRerank("q", make([]string, 513)); return err }, "takes 1 to 512 documents"},
		{"too many characters", func() error {
			docs := make([]string, 30)
			for i := range docs {
				docs[i] = atLimit
			}
			_, err := NewRerank("q", docs)
			return err
		}, "at most 200000 characters in all"},
		{"no text", func() error { _, err := NewEmbed(nil); return err }, "takes 1 to 32 texts"},
		{"too many texts", func() error { _, err := NewEmbed(make([]string, 33)); return err }, "takes 1 to 32 texts"},
		{"an empty text", func() error { _, err := NewEmbed([]string{"a", ""}); return err }, "text 1 is empty"},
		{"a text over the limit", func() error { _, err := NewEmbed([]string{long}); return err }, "text 0 is longer"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.err()
			if err == nil || !strings.Contains(err.Error(), tc.want) || strings.Contains(err.Error(), "é") {
				t.Errorf("error %v, want %q", err, tc.want)
			}
		})
	}
	// The limit counts characters, not bytes; and whitespace is fine in an embed text.
	if _, err := NewRerank("q", []string{atLimit}); err != nil {
		t.Errorf("a document of exactly 8192 characters: %v", err)
	}
	// The bridge refuses a text that is only whitespace, for an embedding as for a rerank.
	if _, err := NewEmbed([]string{"fine", " 	"}); err == nil || err.Error() != "text 1 has no character but whitespace" {
		t.Errorf("a text of whitespace: %v", err)
	}
	if err := CheckText("x", true); err != nil {
		t.Error(err)
	}
}

func TestRequestBeyondTheBodyLimitIsRefusedBeforeTheCall(t *testing.T) {
	// 30 documents of 8192 control characters are 200000 characters at most, and six bytes each once escaped: over 262144 bytes.
	docs := make([]string, 24)
	for i := range docs {
		docs[i] = strings.Repeat("\x01", MaxTextChars)
	}
	r, err := NewRerank("q", docs)
	if err != nil {
		t.Fatal(err)
	}
	sc := &script{}
	_, err = client(t, sc.server(t), quick).Do(context.Background(), r)
	if err == nil || !strings.Contains(err.Error(), "262144") || len(sc.seen) != 0 {
		t.Fatalf("error %v, requests %v", err, sc.seen)
	}
}

func TestPackerFillsJobsWithinEveryLimit(t *testing.T) {
	var p Packer
	n := 0
	for p.Add("a") {
		n++
	}
	if n != MaxEmbedTexts {
		t.Errorf("%d texts to a job, want %d", n, MaxEmbedTexts)
	}
	p.Reset()
	// By characters: 8192 each, 200000 in all, so 24.
	n = 0
	for p.Add(strings.Repeat("a", MaxTextChars)) {
		n++
	}
	if n != 24 {
		t.Errorf("%d long texts to a job, want 24", n)
	}
	// By bytes: six bytes each once escaped.
	p.Reset()
	n = 0
	for p.Add(strings.Repeat("\x01", 7000)) {
		n++
	}
	texts := make([]string, n)
	for i := range texts {
		texts[i] = strings.Repeat("\x01", 7000)
	}
	r, err := NewEmbed(texts)
	if err != nil {
		t.Fatal(err)
	}
	body, err := r.jobBody(300 * time.Second)
	if err != nil || len(body) > MaxRequestBytes {
		t.Errorf("a packed job of %d texts has %d bytes: %v", n, len(body), err)
	}
	if n > 6 {
		t.Errorf("%d escaped texts of 7000 characters fit, which the byte limit does not allow", n)
	}
	// A job's own body is as large as the packer counted it, at most.
	p.Reset()
	for range 5 {
		if !p.Add("é\"<>&\n") {
			t.Fatal("does not fit")
		}
	}
}

func TestRerankResultIsHeldToTheRequest(t *testing.T) {
	r, _ := NewRerank("q", []string{"a", "b", "c"})
	good := `{"model":"m","rankings":[{"index":2,"score":0.9},{"index":0,"score":0.5},{"index":1,"score":-1.5e-3}]}`
	got, err := r.Rerank([]byte(good))
	if err != nil || got.Model != "m" || got.Scores[0] != 0.5 || got.Scores[1] != -0.0015 || got.Scores[2] != 0.9 {
		t.Fatalf("%+v, %v", got, err)
	}
	for name, bad := range map[string]string{
		"a document missing":       `{"model":"m","rankings":[{"index":2,"score":0.9},{"index":0,"score":0.5}]}`,
		"a document twice":         `{"model":"m","rankings":[{"index":2,"score":0.9},{"index":0,"score":0.5},{"index":0,"score":0.1}]}`,
		"an index out of range":    `{"model":"m","rankings":[{"index":3,"score":0.9},{"index":0,"score":0.5},{"index":1,"score":0.1}]}`,
		"a negative index":         `{"model":"m","rankings":[{"index":-1,"score":0.9},{"index":0,"score":0.5},{"index":1,"score":0.1}]}`,
		"a fractional index":       `{"model":"m","rankings":[{"index":1.5,"score":0.9},{"index":0,"score":0.5},{"index":2,"score":0.1}]}`,
		"a score that is a text":   `{"model":"m","rankings":[{"index":2,"score":"0.9"},{"index":0,"score":0.5},{"index":1,"score":0.1}]}`,
		"a score that is null":     `{"model":"m","rankings":[{"index":2,"score":null},{"index":0,"score":0.5},{"index":1,"score":0.1}]}`,
		"a score beyond float64":   `{"model":"m","rankings":[{"index":2,"score":1e999},{"index":0,"score":0.5},{"index":1,"score":0.1}]}`,
		"no score":                 `{"model":"m","rankings":[{"index":2},{"index":0,"score":0.5},{"index":1,"score":0.1}]}`,
		"more documents than sent": `{"model":"m","rankings":[{"index":2,"score":0.9},{"index":0,"score":0.5},{"index":1,"score":0.1},{"index":3,"score":0}]}`,
		"no model":                 `{"rankings":[{"index":2,"score":0.9},{"index":0,"score":0.5},{"index":1,"score":0.1}]}`,
		"an empty model":           `{"model":"","rankings":[{"index":2,"score":0.9},{"index":0,"score":0.5},{"index":1,"score":0.1}]}`,
		"a model with a newline":   `{"model":"m\nx","rankings":[{"index":2,"score":0.9},{"index":0,"score":0.5},{"index":1,"score":0.1}]}`,
		"a very long model":        `{"model":"` + strings.Repeat("m", 257) + `","rankings":[{"index":2,"score":0.9},{"index":0,"score":0.5},{"index":1,"score":0.1}]}`,
		"no rankings":              `{"model":"m"}`,
		"null rankings":            `{"model":"m","rankings":null}`,
		"two values":               good + ` ` + good,
		"not an object":            `[1,2]`,
		"text after the value":     good + `x`,
	} {
		if _, err := r.Rerank([]byte(bad)); err == nil || !strings.HasPrefix(err.Error(), "bridge rerank: the result ") || strings.Contains(err.Error(), "999") {
			t.Errorf("%s: error %v", name, err)
		}
	}
	// A result of the other task is not one of this.
	e, _ := NewEmbed([]string{"a"})
	if _, err := e.Rerank([]byte(good)); err == nil {
		t.Error("an embed request read a rerank result")
	}
}

// unit is a vector of the protocol's length: the numbers given, then zeros.
func unit(parts ...float64) []float64 {
	v := make([]float64, EmbedDimensions)
	copy(v, parts)
	return v
}

func embedBody(dims int, vectors ...[]float64) []byte {
	data, _ := json.Marshal(map[string]any{"model": "m", "dimensions": dims, "vectors": vectors})
	return data
}

func TestEmbedResultIsHeldToTheRequest(t *testing.T) {
	r, _ := NewEmbed([]string{"a", "b"})
	got, err := r.Embed(embedBody(384, unit(0.6, 0.8), unit(1)))
	if err != nil || got.Model != "m" || got.Vectors[0][1] != 0.8 || got.Vectors[1][0] != 1 || len(got.Vectors[1]) != 384 {
		t.Fatalf("%+v, %v", got, err)
	}
	short := []float64{0.6, 0.8}
	for name, bad := range map[string][]byte{
		"a vector missing":           embedBody(384, unit(0.6, 0.8)),
		"a vector too many":          embedBody(384, unit(0.6, 0.8), unit(1), unit(0, 1)),
		"a vector too short":         embedBody(384, unit(0.6, 0.8), unit(1)[:383]),
		"a vector too long":          embedBody(384, unit(0.6, 0.8), append(unit(1), 0)),
		"dimensions that disagree":   embedBody(385, unit(0.6, 0.8), unit(1)),
		"no dimensions":              []byte(`{"model":"m","vectors":[[0.6,0.8],[1,0]]}`),
		"zero dimensions":            []byte(`{"model":"m","dimensions":0,"vectors":[[],[]]}`),
		"a component that is null":   []byte(`{"model":"m","dimensions":384,"vectors":[[null` + strings.Repeat(",0", 383) + `],[1` + strings.Repeat(",0", 383) + `]]}`),
		"a component that is text":   []byte(`{"model":"m","dimensions":384,"vectors":[["1"` + strings.Repeat(",0", 383) + `],[1` + strings.Repeat(",0", 383) + `]]}`),
		"a component beyond float64": []byte(`{"model":"m","dimensions":384,"vectors":[[1e999` + strings.Repeat(",0", 383) + `],[1` + strings.Repeat(",0", 383) + `]]}`),
		"a vector that is null":      []byte(`{"model":"m","dimensions":384,"vectors":[null,[1` + strings.Repeat(",0", 383) + `]]}`),
		"no model":                   []byte(`{"dimensions":384,"vectors":[]}`),
		"no vectors":                 []byte(`{"model":"m","dimensions":384}`),
		"fractional dimensions":      []byte(`{"model":"m","dimensions":384.5,"vectors":[]}`),
		"text after the value":       append(embedBody(384, unit(0.6, 0.8), unit(1)), 'x'),
		"vectors of a short model":   embedBody(2, short, []float64{1, 0}),
	} {
		if _, err := r.Embed(bad); err == nil || !strings.HasPrefix(err.Error(), "bridge embed: the result ") {
			t.Errorf("%s: error %v", name, err)
		}
	}
	rr, _ := NewRerank("q", []string{"d"})
	if _, err := rr.Embed(embedBody(384, unit(1))); err == nil {
		t.Error("a rerank request read an embed result")
	}
}

func TestJobIsCancelledWhenAPollFailsForAnyReason(t *testing.T) {
	var cancelled []string
	sc := accepted(TaskRerank, rerankResult, 1<<30)
	sc.get = func(n int, id string) (int, http.Header, string) {
		if n > 1 {
			return 500, nil, leakText
		}
		return 200, nil, jobText(id, TaskRerank, "running", "", "")
	}
	sc.cancel = func(id string) { cancelled = append(cancelled, id) }
	_, err := client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t))
	if err == nil || err.Error() != "bridge rerank: HTTP 500" || len(cancelled) != 1 {
		t.Fatalf("error %v, cancelled %v", err, cancelled)
	}
	// A job that ended is not cancelled.
	cancelled = nil
	sc = &script{
		post: func(int, []byte) (int, http.Header, string) {
			return 202, nil, jobText(jobOne, TaskRerank, "failed", "", "model_error")
		},
		cancel: func(id string) { cancelled = append(cancelled, id) },
	}
	client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t))
	if len(cancelled) != 0 {
		t.Errorf("a failed job was cancelled: %v", cancelled)
	}
}

func TestSeparatorsBelowSpaceAreBlank(t *testing.T) {
	for _, text := range []string{" ", "\t\n", "\x1c\x1d\x1e\x1f", "  "} {
		if err := CheckText(text, true); err == nil {
			t.Errorf("%q passed as content", text)
		}
	}
	if err := CheckText("\x1cx", true); err != nil {
		t.Error(err)
	}
}

func TestTokenEchoedByTheBridgeIsNeverShown(t *testing.T) {
	// The token as an error code, in an HTTP error and in a job's error.
	for name, sc := range map[string]*script{
		"an HTTP error code": {post: func(int, []byte) (int, http.Header, string) {
			return 401, nil, fmt.Sprintf(`{"error":{"code":%q,"message":%q}}`, token, "Bearer "+token)
		}},
		"a job's error code": {
			post: func(int, []byte) (int, http.Header, string) {
				return 202, nil, jobText(jobOne, TaskRerank, "queued", "", "")
			},
			get: func(n int, id string) (int, http.Header, string) {
				return 200, nil, jobText(id, TaskRerank, "failed", "", token)
			},
		},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t))
			if err == nil || strings.Contains(err.Error(), token) || !strings.Contains(err.Error(), "an unknown error code") {
				t.Fatalf("error %v", err)
			}
		})
	}
	// Every code of protocol v1, as the protocol spells them and not as this package lists them, is shown as itself; nothing else is.
	c := client(t, (&script{}).server(t), quick)
	for _, code := range []string{
		"unauthorized", "not_found", "invalid_request", "method_not_allowed", "body_too_large", "headers_too_large", "request_timeout",
		"capacity_exceeded", "service_busy", "draining", "task_failed", "result_too_large", "deadline_exceeded", "service_restarted",
		"worker_crashed", "worker_start_failed",
	} {
		if got := c.codeText(code); got != code {
			t.Errorf("codeText(%q) = %q", code, got)
		}
	}
	for _, code := range []string{"Unauthorized", "", "model_error", "yes", "unauthorized ", token} {
		if got := c.codeText(code); got != "an unknown error code" {
			t.Errorf("codeText(%q) = %q", code, got)
		}
	}
}

func TestCodeThatHoldsTheTokenIsSuppressedWhateverItLooksLike(t *testing.T) {
	// A client whose token is short, which New refuses: built by hand, to show the second line of defence.
	for _, short := range []string{"task_failed", "fail", "draining", "e"} {
		c := &Client{token: func() string { return short }}
		if got := c.codeText("task_failed"); strings.Contains(short, "task_failed") || strings.Contains("task_failed", short) {
			if got != "an unknown error code" {
				t.Errorf("token %q: code shown as %q", short, got)
			}
		}
	}
	c := &Client{token: func() string { return "task_failed" }}
	if got := c.httpProblem(response{status: 500, body: []byte(`{"error":{"code":"task_failed"}}`)}, 0); got != "HTTP 500 (an unknown error code)" {
		t.Errorf("an HTTP error: %q", got)
	}
}

func TestResultsAreStoredAsTheCheckedFieldsAndNothingElse(t *testing.T) {
	c := client(t, (&script{}).server(t), quick)
	r, _ := NewRerank("q", []string{"a"})
	// A model name that is the token, or holds it, is refused; so is one that is not a model's name.
	for _, model := range []string{token, "model-" + token, "two words", "line" + string(rune(10)) + "break", "<script>", strings.Repeat("m", 129), "-leading"} {
		result := fmt.Sprintf(`{"model":%q,"rankings":[{"index":0,"score":0.5}]}`, model)
		if _, err := c.Rerank(r, []byte(result)); err == nil || strings.Contains(err.Error(), token) {
			t.Errorf("model %q: error %v", model, err)
		}
	}
	for _, model := range []string{"reranker-1", "cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-small-en-v1.5", "m:q4_0@2", strings.Repeat("m", 128)} {
		result := fmt.Sprintf(`{"model":%q,"rankings":[{"index":0,"score":0.5}]}`, model)
		if _, err := c.Rerank(r, []byte(result)); err != nil {
			t.Errorf("model %q: %v", model, err)
		}
	}
	// What an extra member says does not survive: the stored form is written from the checked fields.
	result := `{"model":"m","echo":"Bearer ` + token + `","rankings":[{"index":0,"score":0.25,"echo":"` + token + `"}],"more":{"x":1}}`
	ranked, err := c.Rerank(r, []byte(result))
	if err != nil {
		t.Fatal(err)
	}
	if got := string(ranked.JSON()); got != `{"model":"m","rankings":[{"index":0,"score":0.25}]}` {
		t.Errorf("stored %s", got)
	}
	e, _ := NewEmbed([]string{"a", "b"})
	with := strings.Replace(string(embedBody(384, unit(0.6, 0.8), unit(1))), `{"dimensions"`, `{"note":"`+token+`","dimensions"`, 1)
	embedded, err := c.Embed(e, []byte(with))
	if err != nil {
		t.Fatal(err)
	}
	if got := string(embedded.JSON()); strings.Contains(got, token) || strings.Contains(got, "note") || len(embedded.Vectors[0]) != 384 {
		t.Errorf("stored %.80s", got)
	}
	// What is stored is a result again, equal to what it was made from.
	if again, err := e.Embed(embedded.JSON()); err != nil || string(again.JSON()) != string(embedded.JSON()) {
		t.Errorf("the stored result does not read back: %v", err)
	}
	if again, err := r.Rerank(ranked.JSON()); err != nil || string(again.JSON()) != string(ranked.JSON()) {
		t.Errorf("the stored result does not read back: %v", err)
	}
}

func TestTokenThatIsSpelledByTheStoredNumbersIsRefused(t *testing.T) {
	// A token is any printable ASCII, so it can be the very text a rebuilt vector or ranking is written as. What is to be stored is searched for it.
	component := "0.051031"
	numeric := strings.Repeat(component+",", 5) + component
	c, err := New("http://127.0.0.1:1/v1", numeric, quick)
	if err != nil {
		t.Fatal(err)
	}
	e, _ := NewEmbed([]string{"a"})
	vector := make([]float64, 384)
	for i := range vector {
		vector[i] = 0.051031
	}
	if _, err := e.Embed(embedBody(384, vector)); err != nil {
		t.Fatalf("the vector must be a valid one: %v", err)
	}
	if _, err := c.Embed(e, embedBody(384, vector)); err == nil || strings.Contains(err.Error(), numeric) || !strings.HasPrefix(err.Error(), "bridge embed: the result ") {
		t.Errorf("error %v", err)
	}
	r, _ := NewRerank("q", []string{"d"})
	spelled := `{"model":"m","rankings":[{"index":0,"score":0.5}]}`
	structural := `{"index":0,"score":0.5}`
	c, err = New("http://127.0.0.1:1/v1", structural+strings.Repeat("x", 20), quick)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Rerank(r, []byte(spelled)); err != nil {
		t.Errorf("a token that is not in the result: %v", err)
	}
	c, _ = New("http://127.0.0.1:1/v1", `{"index":0,"score":0.5}`+strings.Repeat("]", 10), quick)
	if _, err := c.Rerank(r, []byte(`{"model":"m","rankings":[{"index":0,"score":0.5}]}`)); err != nil {
		t.Errorf("a token that is longer than the result's text: %v", err)
	}
	spell := `"model":"m","rankings":[{"index":0,"score":0.5}]}`
	c, err = New("http://127.0.0.1:1/v1", spell, quick)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Rerank(r, []byte(spelled)); err == nil || strings.Contains(err.Error(), "rankings") {
		t.Errorf("a token that is the stored text: %v", err)
	}
}

func TestEmbedVectorsMustBeUnitVectorsOf384Dimensions(t *testing.T) {
	r, _ := NewEmbed([]string{"a", "b"})
	// 384 components, normalised and rounded to six decimals as the bridge does: the squared length is off by rounding alone.
	vector := func(shift int) []float64 {
		v := make([]float64, EmbedDimensions)
		var sum float64
		for i := range v {
			v[i] = float64((i*7+shift)%13+1) / 10
			sum += v[i] * v[i]
		}
		for i := range v {
			v[i] = math.Round(v[i]/math.Sqrt(sum)*1e6) / 1e6
		}
		return v
	}
	if _, err := r.Embed(embedBody(384, vector(0), vector(5))); err != nil {
		t.Errorf("rounded unit vectors of 384 components: %v", err)
	}
	// The dimensions of another model, however well formed, are not protocol v1's.
	other := func(n int) []float64 {
		v := make([]float64, n)
		v[0] = 1
		return v
	}
	for _, n := range []int{1, 2, 3, 383, 385, 768} {
		if _, err := r.Embed(embedBody(n, other(n), other(n))); err == nil || err.Error() != "bridge embed: the result is not of the dimensions protocol v1 gives" {
			t.Errorf("%d dimensions: %v", n, err)
		}
	}
	for name, bad := range map[string][]byte{
		"vectors of length 2":                 embedBody(384, unit(2), unit(2)),
		"a zero vector":                       embedBody(384, unit(), unit(1)),
		"a vector a little long":              embedBody(384, unit(0.6, 0.81), unit(1)),
		"a vector a little short":             embedBody(384, unit(0.6, 0.79), unit(1)),
		"components that overflow":            embedBody(384, unit(1e300, 1e300), unit(1)),
		"a vector with one component dropped": embedBody(384, vector(0)[:383], vector(1)),
	} {
		if _, err := r.Embed(bad); err == nil || !strings.HasPrefix(err.Error(), "bridge embed: the result ") {
			t.Errorf("%s: error %v", name, err)
		}
	}
}

func TestJobIdGrammarIsTheWorkersOwn(t *testing.T) {
	for id, ok := range map[string]bool{
		jobOne:                 true,
		"a-" + jobOne:          true,
		"0b-" + jobOne:         true,
		"instance-1-" + jobOne: true,
		"-" + jobOne:           false,
		"-a-" + jobOne:         false,
		"--" + jobOne:          false,
		"-abc-" + jobOne:       false,
		"a" + strings.Repeat("b", 16) + "-" + jobOne: false,
		"A-" + jobOne:   false,
		"a_b-" + jobOne: false,
		jobOne[1:]:      false,
		jobOne + "0":    false,
	} {
		if got := jobID.MatchString(id); got != ok {
			t.Errorf("%q: %v, want %v", id, got, ok)
		}
	}
}

// resolver answers every name with these addresses.
func resolver(ips ...string) func(context.Context, string) ([]net.IPAddr, error) {
	return func(context.Context, string) ([]net.IPAddr, error) {
		var found []net.IPAddr
		for _, ip := range ips {
			found = append(found, net.IPAddr{IP: net.ParseIP(ip)})
		}
		return found, nil
	}
}

func TestPlainHTTPDialsLoopbackAddressesOnly(t *testing.T) {
	var hits int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		w.WriteHeader(202)
		io.WriteString(w, jobText(jobOne, TaskRerank, "succeeded", rerankResult, ""))
	}))
	t.Cleanup(srv.Close)
	_, port, _ := net.SplitHostPort(strings.TrimPrefix(srv.URL, "http://"))
	endpoint := "http://localhost:" + port + "/v1"
	// A name that resolves to another machine is refused before any connection, with nothing sent.
	for _, ip := range []string{"192.0.2.1", "10.255.255.1", "2001:db8::1", "::ffff:192.0.2.1"} {
		c, err := newClient(endpoint, token, quick, resolver(ip))
		if err != nil {
			t.Fatal(err)
		}
		start := time.Now()
		_, err = c.Do(context.Background(), rerankRequest(t))
		if err == nil || err.Error() != "bridge rerank: "+errNotLoopback.Error() || time.Since(start) > 2*time.Second || hits != 0 {
			t.Errorf("resolving to %s: error %v after %v, %d requests", ip, err, time.Since(start), hits)
		}
	}
	// Among several addresses only the loopback ones are dialled.
	c, _ := newClient(endpoint, token, quick, resolver("192.0.2.1", "127.0.0.1", "::1"))
	if _, err := c.Do(context.Background(), rerankRequest(t)); err != nil || hits != 1 {
		t.Errorf("error %v, %d requests", err, hits)
	}
	// A failed lookup is a failed lookup, not a reason to dial something else.
	failing := func(context.Context, string) ([]net.IPAddr, error) {
		return nil, &net.DNSError{Err: "no such host", Name: "localhost"}
	}
	c, _ = newClient(endpoint, token, quick, failing)
	if _, err := c.Do(context.Background(), rerankRequest(t)); err == nil || err.Error() != "bridge rerank: lookup failed" {
		t.Errorf("error %v", err)
	}
	// An address that is not an IP and a name are told apart; the dial refuses what it cannot place.
	dial := loopbackOnly(&net.Dialer{Timeout: time.Second}, resolver("192.0.2.1"))
	for _, address := range []string{"192.0.2.1:80", "[2001:db8::1]:80", "no-port", "example.test:80"} {
		if conn, err := dial(context.Background(), "tcp", address); err == nil || !errors.Is(err, errNotLoopback) {
			if conn != nil {
				conn.Close()
			}
			t.Errorf("dial %s: %v", address, err)
		}
	}
	// A literal loopback address needs no lookup.
	conn, err := loopbackOnly(&net.Dialer{Timeout: time.Second}, failing)(context.Background(), "tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	conn.Close()
}

func TestHTTPSIsNotHeldToLoopback(t *testing.T) {
	// An https endpoint on another host is allowed: its dial is the ordinary one, and the certificate protects the token.
	if _, err := New("https://bridge.example.invalid/v1", token, quick); err != nil {
		t.Error(err)
	}
	for _, endpoint := range []string{"http://bridge.example.invalid/v1", "http://192.0.2.1/v1", "http://[2001:db8::1]:8090/v1", "http://localhost.example.invalid/v1"} {
		if _, err := New(endpoint, token, quick); err == nil {
			t.Errorf("%s accepted", endpoint)
		}
	}
	for _, endpoint := range []string{"http://localhost:8090/v1", "http://LOCALHOST/v1", "http://127.0.0.1:8090/v1", "http://127.1.2.3/v1", "http://[::1]:8090/v1"} {
		if _, err := New(endpoint, token, quick); err != nil {
			t.Errorf("%s: %v", endpoint, err)
		}
	}
}

func TestRetryAfterBeyondTheTimeLeftFailsAtOnceWithItsStatus(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sc := &script{post: func(int, []byte) (int, http.Header, string) {
			return 429, http.Header{"Retry-After": {"120"}}, `{"error":{"code":"capacity_exceeded","message":"x"}}`
		}}
		timing := quick
		timing.Deadline = 300 * time.Millisecond
		// Two minutes of Retry-After in units of a second: beyond what is left.
		timing.RetryUnit = time.Second
		start := time.Now()
		c, _ := piped(t, sc.handler(), timing)
		_, err := c.Do(context.Background(), rerankRequest(t))
		if err == nil || err.Error() != "bridge rerank: HTTP 429 (capacity_exceeded)" || time.Since(start) != 0 || sc.posts != 1 {
			t.Fatalf("error %v after %v, %d posts", err, time.Since(start), sc.posts)
		}
		// The same after one wait that did fit.
		sc = &script{post: func(n int, _ []byte) (int, http.Header, string) {
			after := "1"
			if n > 1 {
				after = "3600"
			}
			return 503, http.Header{"Retry-After": {after}}, `{"error":{"code":"draining","message":"x"}}`
		}}
		timing.RetryUnit = 10 * time.Millisecond
		c, _ = piped(t, sc.handler(), timing)
		_, err = c.Do(context.Background(), rerankRequest(t))
		if err == nil || err.Error() != "bridge rerank: HTTP 503 (draining) after 1 retries" || sc.posts != 2 {
			t.Fatalf("error %v, %d posts", err, sc.posts)
		}
	})
}

func TestRetryAfterOfMoreThanThreeHundredSecondsIsHonoured(t *testing.T) {
	sc := accepted(TaskRerank, rerankResult, 0)
	post := sc.post
	var first time.Time
	var gap time.Duration
	sc.post = func(n int, b []byte) (int, http.Header, string) {
		if n == 1 {
			first = time.Now()
			return 429, http.Header{"Retry-After": {"301"}}, `{"error":{"code":"capacity_exceeded","message":"x"}}`
		}
		gap = time.Since(first)
		return post(n, b)
	}
	timing := quick
	timing.RetryUnit = time.Millisecond
	if _, err := client(t, sc.server(t), timing).Do(context.Background(), rerankRequest(t)); err != nil {
		t.Fatal(err)
	}
	if gap < 300*time.Millisecond {
		t.Errorf("the retry came after %v: Retry-After 301 was taken for one second", gap)
	}
}

func TestBusyBridgeUntilTheDeadlineKeepsItsStatusAndClaimsNoCancel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var cancels int
		sc := &script{post: func(int, []byte) (int, http.Header, string) {
			return 429, http.Header{"Retry-After": {"1"}}, `{"error":{"code":"capacity_exceeded","message":"x"}}`
		}, cancel: func(string) { cancels++ }}
		timing := quick
		timing.Retries = 1000
		timing.RetryUnit = 20 * time.Millisecond
		timing.Deadline = 110 * time.Millisecond
		c, _ := piped(t, sc.handler(), timing)
		_, err := c.Do(context.Background(), rerankRequest(t))
		// The wait that no longer fits is not slept: the bridge's own answer is the error.
		if err == nil || err.Error() != "bridge rerank: HTTP 429 (capacity_exceeded) after 5 retries" || cancels != 0 {
			t.Fatalf("error %v, %d cancels", err, cancels)
		}
		// A submission that then hangs until the deadline: it was written and not answered, so its outcome is unknown; the status of the last answer is still in the error, and no cancel is claimed, for there is no job id.
		var posts int
		hang := &script{post: func(int, []byte) (int, http.Header, string) {
			posts++
			if posts == 1 {
				return 429, http.Header{"Retry-After": {"1"}}, `{"error":{"code":"capacity_exceeded","message":"x"}}`
			}
			time.Sleep(300 * time.Millisecond)
			return 202, nil, jobText(jobOne, TaskRerank, "queued", "", "")
		}, cancel: func(string) { cancels++ }}
		timing.Retries = 3
		timing.RetryUnit = 5 * time.Millisecond
		c, _ = piped(t, hang.handler(), timing)
		_, err = c.Do(context.Background(), rerankRequest(t))
		want := "bridge rerank: no result within 110ms (the submission's outcome is unknown, last HTTP status 429)"
		if err == nil || err.Error() != want || cancels != 0 {
			t.Fatalf("error %v, %d cancels, want %q", err, cancels, want)
		}
	})
}

func TestPollFailureKeepsItsStatusWhateverTheCancelTakes(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var mu sync.Mutex
		var cancels []string
		sc := accepted(TaskRerank, rerankResult, 1<<30)
		sc.get = func(n int, id string) (int, http.Header, string) {
			if n > 1 {
				return 502, nil, leakText
			}
			return 200, nil, jobText(id, TaskRerank, "running", "", "")
		}
		// The cancel outlasts the job's deadline.
		sc.cancel = func(id string) {
			mu.Lock()
			cancels = append(cancels, id)
			mu.Unlock()
			time.Sleep(300 * time.Millisecond)
		}
		timing := quick
		timing.Deadline = 150 * time.Millisecond
		c, _ := piped(t, sc.handler(), timing)
		c.cancelWait = time.Second
		start := time.Now()
		_, err := c.Do(context.Background(), rerankRequest(t))
		mu.Lock()
		defer mu.Unlock()
		if err == nil || err.Error() != "bridge rerank: HTTP 502" || len(cancels) != 1 || cancels[0] != jobOne {
			t.Fatalf("error %v, cancels %v", err, cancels)
		}
		if time.Since(start) < 300*time.Millisecond {
			t.Errorf("the cancel did not take its time: %v", time.Since(start))
		}
	})
}

func TestCancelThatNeverAnswersDoesNotHoldTheRunUp(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sc := accepted(TaskRerank, rerankResult, 1<<30)
		sc.cancel = func(string) { time.Sleep(2 * time.Second) }
		timing := quick
		timing.Deadline = 60 * time.Millisecond
		c, _ := piped(t, sc.handler(), timing)
		c.cancelWait = 100 * time.Millisecond
		start := time.Now()
		_, err := c.Do(context.Background(), rerankRequest(t))
		if err == nil || err.Error() != "bridge rerank: no result within 60ms (status running); cancel was requested" || time.Since(start) != timing.Deadline+c.cancelWait {
			t.Fatalf("error %v after %v", err, time.Since(start))
		}
	})
}

// stalling is a bridge that sends the headers of its answer and then nothing of the body until the test ends.
func stalling(t *testing.T, status int, extra http.Header, cancels *int32) http.Handler {
	t.Helper()
	release := make(chan struct{})
	t.Cleanup(func() { close(release) })
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// The submission is read in full before the answer starts.
		io.Copy(io.Discard, r.Body)
		if strings.HasSuffix(r.URL.Path, "/cancel") {
			atomic.AddInt32(cancels, 1)
			return
		}
		maps.Copy(w.Header(), extra)
		w.Header().Set("Content-Length", "1000")
		w.WriteHeader(status)
		w.(http.Flusher).Flush()
		<-release
	})
}

func TestStatusOfAnAnswerWhoseBodyStallsIsStillReported(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var cancels int32
		bridge := stalling(t, 429, http.Header{"Retry-After": {"1"}}, &cancels)
		timing := quick
		timing.Deadline = 150 * time.Millisecond
		c, _ := piped(t, bridge, timing)
		_, err := c.Do(context.Background(), rerankRequest(t))
		// A refusal is a refusal, whatever became of the rest of it: no doubt about the submission, nothing to cancel.
		want := "bridge rerank: no result within 150ms (status not submitted, last HTTP status 429)"
		if err == nil || err.Error() != want || atomic.LoadInt32(&cancels) != 0 {
			t.Fatalf("error %v, %d cancels, want %q", err, cancels, want)
		}
	})
}

func TestAcceptedSubmissionWhoseBodyNeverComesIsOfUnknownOutcome(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var cancels int32
		bridge := stalling(t, 202, nil, &cancels)
		timing := quick
		timing.Deadline = 150 * time.Millisecond
		c, _ := piped(t, bridge, timing)
		_, err := c.Do(context.Background(), rerankRequest(t))
		want := "bridge rerank: no result within 150ms (the submission's outcome is unknown, last HTTP status 202)"
		if err == nil || err.Error() != want || atomic.LoadInt32(&cancels) != 0 {
			t.Fatalf("error %v, %d cancels, want %q", err, cancels, want)
		}
	})
}

func TestAnswerThatIsCutOffOrTooLargeKeepsItsStatus(t *testing.T) {
	cut := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "100")
		w.WriteHeader(http.StatusAccepted)
		io.WriteString(w, `{"id":"0`)
	}))
	t.Cleanup(cut.Close)
	_, err := client(t, cut, quick).Do(context.Background(), rerankRequest(t))
	if err == nil || err.Error() != "bridge rerank: connection closed (the response was HTTP 202); the submission's outcome is unknown" {
		t.Errorf("a body that was cut off: %v", err)
	}
	huge := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadGateway)
		io.WriteString(w, strings.Repeat("x", maxResponseBytes+10))
	}))
	t.Cleanup(huge.Close)
	_, err = client(t, huge, quick).Do(context.Background(), rerankRequest(t))
	if err == nil || err.Error() != fmt.Sprintf("bridge rerank: the response is larger than %d bytes (the response was HTTP 502); the submission's outcome is unknown", maxResponseBytes) {
		t.Errorf("a body that was too large: %v", err)
	}
}

func TestCancelThatCannotBeSentIsReportedAsAttemptedOnly(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		release := make(chan struct{})
		t.Cleanup(func() { close(release) })
		var door *pipes
		bridge := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == http.MethodPost && r.URL.Path == "/v1/jobs":
				w.WriteHeader(http.StatusAccepted)
				io.WriteString(w, jobText(jobOne, TaskRerank, "queued", "", ""))
			default:
				// The first poll takes the bridge's door away and never answers: the cancel will find no one to talk to.
				door.Close()
				<-release
			}
		})
		timing := quick
		timing.Deadline = 150 * time.Millisecond
		c, listener := piped(t, bridge, timing)
		door = listener
		c.cancelWait = 200 * time.Millisecond
		_, err := c.Do(context.Background(), rerankRequest(t))
		want := "bridge rerank: no result within 150ms (status queued); a cancel was attempted"
		if err == nil || err.Error() != want {
			t.Fatalf("error %v, want %q", err, want)
		}
	})
}

func TestSubmissionRefusedBeforeItWasWrittenIsNotUnknown(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	url := srv.URL
	srv.Close()
	c, _ := New(url+"/v1", token, quick)
	_, err := c.Do(context.Background(), rerankRequest(t))
	if err == nil || err.Error() != "bridge rerank: connection failed" {
		t.Fatalf("error %v", err)
	}
}

func TestAnswerToASubmissionThatIsNoUsableJobHasAnUnknownOutcome(t *testing.T) {
	suffix := " (the response was HTTP 202); the submission's outcome is unknown"
	for name, tc := range map[string]struct{ body, want string }{
		"an empty body":         {"", "the job is malformed"},
		"a body that is none":   {"{" + leakText, "the job is malformed"},
		"an id that is none":    {jobText("job-1", TaskRerank, "queued", "", ""), "the job has an id that is not one the bridge gives"},
		"another task":          {jobText(jobOne, TaskEmbed, "queued", "", ""), "the job is of another task than the one submitted"},
		"a status that is none": {jobText(jobOne, TaskRerank, "paused", "", ""), "the job has an unknown status"},
	} {
		t.Run(name, func(t *testing.T) {
			sc := &script{post: func(int, []byte) (int, http.Header, string) { return 202, nil, tc.body }}
			_, err := client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t))
			if err == nil || err.Error() != "bridge rerank: "+tc.want+suffix || sc.gets != 0 {
				t.Fatalf("error %v, %d polls", err, sc.gets)
			}
		})
	}
}

func TestGatewayAnswerWhoseBodyStallsAfterTheSubmissionWasReadHasAnUnknownOutcome(t *testing.T) {
	for _, status := range []int{500, 502, 504} {
		t.Run(fmt.Sprint(status), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var cancels int32
				bridge := stalling(t, status, nil, &cancels)
				timing := quick
				timing.Deadline = 150 * time.Millisecond
				c, _ := piped(t, bridge, timing)
				_, err := c.Do(context.Background(), rerankRequest(t))
				want := fmt.Sprintf("bridge rerank: no result within 150ms (the submission's outcome is unknown, last HTTP status %d)", status)
				if err == nil || err.Error() != want || atomic.LoadInt32(&cancels) != 0 {
					t.Fatalf("error %v, %d cancels, want %q", err, cancels, want)
				}
			})
		})
	}
	// Cut off and not stalled: the same words, with the status.
	cut := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Length", "100")
		w.WriteHeader(http.StatusGatewayTimeout)
		io.WriteString(w, "<html>")
	}))
	t.Cleanup(cut.Close)
	_, err := client(t, cut, quick).Do(context.Background(), rerankRequest(t))
	if err == nil || err.Error() != "bridge rerank: connection closed (the response was HTTP 504); the submission's outcome is unknown" {
		t.Errorf("error %v", err)
	}
	// A whole 504 is no job either.
	sc := &script{post: func(int, []byte) (int, http.Header, string) { return 504, nil, "<html>" + leakText }}
	_, err = client(t, sc.server(t), quick).Do(context.Background(), rerankRequest(t))
	if err == nil || err.Error() != "bridge rerank: HTTP 504; the submission's outcome is unknown" {
		t.Errorf("error %v", err)
	}
}

func TestRefusalByTheBridgeWhoseBodyStallsIsStillNotSubmitted(t *testing.T) {
	for _, status := range []int{400, 401, 404, 413, 429, 503} {
		t.Run(fmt.Sprint(status), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var cancels int32
				bridge := stalling(t, status, nil, &cancels)
				timing := quick
				timing.Deadline = 150 * time.Millisecond
				c, _ := piped(t, bridge, timing)
				_, err := c.Do(context.Background(), rerankRequest(t))
				want := fmt.Sprintf("bridge rerank: no result within 150ms (status not submitted, last HTTP status %d)", status)
				if err == nil || err.Error() != want || atomic.LoadInt32(&cancels) != 0 {
					t.Fatalf("error %v, %d cancels, want %q", err, cancels, want)
				}
			})
		})
	}
}
