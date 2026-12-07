package model

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

const okReply = `{"choices":[{"index":0,"message":{"role":"assistant","content":"{\"a\":1}"},"finish_reason":"stop"}],"usage":{"completion_tokens":5}}`

func testClient() *Client {
	c := NewClient()
	c.Backoff = time.Millisecond
	return c
}

// serve answers the n-th request (from 1) with what the function returns.
func serve(t *testing.T, answer func(n int) (status int, body string)) (*httptest.Server, *atomic.Int64) {
	t.Helper()
	var count atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		status, body := answer(int(count.Add(1)))
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv, &count
}

func TestBody(t *testing.T) {
	temperature, topP := 0.8, 0.95
	full := Request{
		Model: "gpt-oss-20b",
		Messages: []Message{
			{Role: "system", Content: "Be brief."},
			{Role: "user", Content: "Write a posting."},
		},
		Temperature: &temperature,
		TopP:        &topP,
		MaxTokens:   512,
		Seed:        43,
		SchemaName:  "postings",
		Schema:      json.RawMessage(`{ "type": "object", "required": [] }`),
	}
	got, err := full.Body()
	if err != nil {
		t.Fatal(err)
	}
	want := `{"model":"gpt-oss-20b","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Write a posting."}],"temperature":0.8,"top_p":0.95,"max_tokens":512,"seed":43,"response_format":{"type":"json_schema","json_schema":{"name":"postings","strict":true,"schema":{"type":"object","required":[]}}},"chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"low"}}`
	if string(got) != want {
		t.Errorf("Body:\n got %s\nwant %s", got, want)
	}

	bare := Request{
		Model:      "m",
		Messages:   []Message{{Role: "user", Content: "Hi."}},
		MaxTokens:  8,
		SchemaName: "n",
		// Member order is kept as written; only the spacing goes.
		Schema: json.RawMessage("{\n  \"required\": [\"b\", \"a\"],\n  \"type\": \"object\"\n}"),
	}
	got, err = bare.Body()
	if err != nil {
		t.Fatal(err)
	}
	want = `{"model":"m","messages":[{"role":"user","content":"Hi."}],"max_tokens":8,"seed":0,"response_format":{"type":"json_schema","json_schema":{"name":"n","strict":true,"schema":{"required":["b","a"],"type":"object"}}},"chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"low"}}`
	if string(got) != want {
		t.Errorf("Body without optional parts:\n got %s\nwant %s", got, want)
	}
}

func TestCompleteSendsTheBodyAndReadsTheReply(t *testing.T) {
	type seen struct {
		method, path, contentType, body string
		authorization                   []string
	}
	got := make(chan seen, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		got <- seen{r.Method, r.URL.Path, r.Header.Get("Content-Type"), string(body), r.Header.Values("Authorization")}
		io.WriteString(w, okReply)
	}))
	defer srv.Close()
	t.Setenv("OPENAI_API_KEY", "must-not-be-sent")

	reply, err := testClient().Complete(context.Background(), srv.URL+"/v1", []byte(`{"model":"m"}`))
	if err != nil {
		t.Fatal(err)
	}
	if reply != (Reply{Content: `{"a":1}`, FinishReason: "stop"}) {
		t.Errorf("reply = %+v", reply)
	}
	s := <-got
	if s.method != "POST" || s.path != "/v1/chat/completions" || s.contentType != "application/json" || s.body != `{"model":"m"}` {
		t.Errorf("the server saw %+v", s)
	}
	if len(s.authorization) != 0 {
		t.Error("an Authorization header was sent")
	}
}

// firstChoiceText is a complete choice, for the cases that are about the ones after it.
const firstChoiceText = `{"message":{"content":"a"},"finish_reason":"stop"}`

func TestCompleteReplyShapes(t *testing.T) {
	cases := []struct {
		name    string
		body    string
		want    Reply
		wantErr string
	}{
		{"length", `{"choices":[{"message":{"content":"{\"a\":"},"finish_reason":"length"}]}`, Reply{Content: `{"a":`, FinishReason: "length"}, ""},
		{"null content", `{"choices":[{"message":{"content":null},"finish_reason":"stop"}]}`, Reply{FinishReason: "stop"}, ""},
		{"empty content", `{"choices":[{"message":{"content":""},"finish_reason":"stop"}]}`, Reply{FinishReason: "stop"}, ""},
		{"no content", `{"choices":[{"message":{"role":"assistant"},"finish_reason":"stop"}]}`, Reply{FinishReason: "stop"}, ""},
		{"another finish reason", `{"choices":[{"message":{"content":"x"},"finish_reason":"content_filter"}]}`, Reply{Content: "x", FinishReason: "content_filter"}, ""},
		{"null finish reason", `{"choices":[{"message":{"content":"x"},"finish_reason":null}]}`, Reply{}, "response's first choice has no finish_reason"},
		{"empty finish reason", `{"choices":[{"message":{"content":"x"},"finish_reason":""}]}`, Reply{}, "response's first choice has no finish_reason"},
		{"no finish reason", `{"choices":[{"message":{"content":"x"}}]}`, Reply{}, "response's first choice has no finish_reason"},
		{"a finish reason that is no string", `{"choices":[{"message":{"content":"x"},"finish_reason":0}]}`, Reply{}, "response is not a chat completion in JSON"},
		{"a null choice", `{"choices":[null]}`, Reply{}, "response's first choice is null"},
		{"a null choice before a good one", `{"choices":[null,{"message":{"content":"x"},"finish_reason":"stop"}]}`, Reply{}, "response's first choice is null"},
		{"no message", `{"choices":[{"finish_reason":"stop"}]}`, Reply{}, "response's first choice has no message"},
		{"a null message", `{"choices":[{"message":null,"finish_reason":"stop"}]}`, Reply{}, "response's first choice has no message"},
		{"a message that is no object", `{"choices":[{"message":"x","finish_reason":"stop"}]}`, Reply{}, "response is not a chat completion in JSON"},
		{"no choices member", `{"object":"chat.completion"}`, Reply{}, "response has no choices"},
		{"only the first choice", `{"choices":[{"message":{"content":"a"},"finish_reason":"stop"},{"message":{"content":"b"},"finish_reason":"length"}]}`, Reply{Content: "a", FinishReason: "stop"}, ""},
		{"no choices", `{"choices":[]}`, Reply{}, "response has no choices"},
		{"not JSON", `<html>busy</html>`, Reply{}, "response is not a chat completion in JSON"},
		// Every choice is checked, though only the first is used.
		{"a second choice that is a string", `{"choices":[` + firstChoiceText + `,"b"]}`, Reply{}, "response is not a chat completion in JSON"},
		{"a second choice that is a number", `{"choices":[` + firstChoiceText + `,7]}`, Reply{}, "response is not a chat completion in JSON"},
		{"a second choice that is null", `{"choices":[` + firstChoiceText + `,null]}`, Reply{}, "response is not a chat completion in JSON"},
		{"a second choice that is a list", `{"choices":[` + firstChoiceText + `,[]]}`, Reply{}, "response is not a chat completion in JSON"},
		{"a second choice with a finish reason that is no string", `{"choices":[` + firstChoiceText + `,{"message":{"content":"b"},"finish_reason":0}]}`, Reply{}, "response is not a chat completion in JSON"},
		{"a second choice with a message that is no object", `{"choices":[` + firstChoiceText + `,{"message":"b","finish_reason":"stop"}]}`, Reply{}, "response is not a chat completion in JSON"},
		{"a second choice with a null message", `{"choices":[` + firstChoiceText + `,{"message":null,"finish_reason":"stop"}]}`, Reply{}, "response is not a chat completion in JSON"},
		{"a second choice with content that is no string", `{"choices":[` + firstChoiceText + `,{"message":{"content":["b"]},"finish_reason":"stop"}]}`, Reply{}, "response is not a chat completion in JSON"},
		{"a third choice that is malformed", `{"choices":[` + firstChoiceText + `,{"message":{"content":"b"},"finish_reason":"stop"},{"finish_reason":false}]}`, Reply{}, "response is not a chat completion in JSON"},
		// Only the first choice must be complete: a later one may lack members or hold nulls.
		{"later choices that are incomplete", `{"choices":[` + firstChoiceText + `,{"index":1},{"message":{"role":"assistant"}},{"message":{"content":null},"finish_reason":null}]}`, Reply{Content: "a", FinishReason: "stop"}, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv, count := serve(t, func(int) (int, string) { return 200, tc.body })
			reply, err := testClient().Complete(context.Background(), srv.URL, nil)
			if tc.wantErr == "" {
				if err != nil || reply != tc.want {
					t.Fatalf("reply = %+v, err = %v; want %+v", reply, err, tc.want)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("err = %v, want it to contain %q", err, tc.wantErr)
			}
			if count.Load() != 1 {
				t.Errorf("%d requests, want 1: a malformed reply is not retried", count.Load())
			}
		})
	}
}

func TestResponseWithAMemberTwiceIsAnError(t *testing.T) {
	const first, second = `{"message":{"content":"a"},"finish_reason":"length"}`, `{"message":{"content":"b"},"finish_reason":"stop"}`
	cases := []struct {
		name string
		body string
		want string
	}{
		// A decoder that keeps the last member would return the second of each pair.
		{"choices twice", `{"choices":[` + first + `],"choices":[` + second + `]}`, "response: $.choices: duplicate member"},
		{"finish_reason twice", `{"choices":[{"message":{"content":"a"},"finish_reason":"length","finish_reason":"stop"}]}`, "response: $.choices[0].finish_reason: duplicate member"},
		{"content twice", `{"choices":[{"message":{"content":"a","content":"b"},"finish_reason":"stop"}]}`, "response: $.choices[0].message.content: duplicate member"},
		{"message twice", `{"choices":[{"message":{"content":"a"},"message":{"content":"b"},"finish_reason":"stop"}]}`, "response: $.choices[0].message: duplicate member"},
		{"a member twice outside the choices", `{"choices":[` + second + `],"usage":{"total_tokens":1,"total_tokens":2}}`, "response: $.usage.total_tokens: duplicate member"},
		{"a member twice in a later choice", `{"choices":[` + second + `,{"message":{"content":"a"},"finish_reason":"length","finish_reason":"stop"}]}`, "response: $.choices[1].finish_reason: duplicate member"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv, count := serve(t, func(int) (int, string) { return 200, tc.body })
			reply, err := testClient().Complete(context.Background(), srv.URL, nil)
			if want := "POST " + srv.URL + "/chat/completions: " + tc.want; err == nil || err.Error() != want {
				t.Fatalf("reply = %+v, err = %v; want the error %q", reply, err, want)
			}
			if count.Load() != 1 {
				t.Errorf("%d requests, want 1: the same server would send the same response again", count.Load())
			}
		})
	}
}

func TestEnvelopeIsNotHeldToTheLimitsOfARecord(t *testing.T) {
	const choices = `"choices":[{"message":{"content":"{\"a\":1}"},"finish_reason":"stop"}]`
	cases := map[string]string{
		// Outside the number range of a record; no member of the reply.
		"an unused number of 1e401":          `{"created":1e401,` + choices + `}`,
		"an unused number of 401 digits":     `{"system_fingerprint":` + strings.Repeat("9", 401) + `,` + choices + `}`,
		"an unused number in the choice":     `{"choices":[{"logprobs":{"token":-1e-401},"message":{"content":"{\"a\":1}"},"finish_reason":"stop"}]}`,
		"an unused member 513 levels deep":   `{"timings":` + strings.Repeat("[", 512) + strings.Repeat("]", 512) + `,` + choices + `}`,
		"an unused member 2000 levels deep":  `{` + choices + `,"timings":` + strings.Repeat(`{"a":`, 2000) + `1` + strings.Repeat("}", 2000) + `}`,
		"both, in a completion of two parts": `{"usage":{"cost":1e-9999,"detail":` + strings.Repeat("[", 600) + strings.Repeat("]", 600) + `},` + choices + `}`,
	}
	for name, body := range cases {
		t.Run(name, func(t *testing.T) {
			srv, count := serve(t, func(int) (int, string) { return 200, body })
			reply, err := testClient().Complete(context.Background(), srv.URL, nil)
			if err != nil || reply != (Reply{Content: `{"a":1}`, FinishReason: "stop"}) {
				t.Fatalf("reply = %+v, err = %v; want the completion read", reply, err)
			}
			if count.Load() != 1 {
				t.Errorf("%d requests, want 1", count.Load())
			}
		})
	}
}

func TestOnlyTheExactMemberNamesAreRead(t *testing.T) {
	const exact, other = `{"message":{"content":"a"},"finish_reason":"length"}`, `{"message":{"content":"b"},"finish_reason":"stop"}`
	cases := []struct {
		name    string
		body    string
		want    Reply
		wantErr string
	}{
		// A decoder that matches names without regard to case fills one field from both and keeps the last.
		{"another spelling after choices", `{"choices":[` + exact + `],"CHOICES":[` + other + `]}`, Reply{Content: "a", FinishReason: "length"}, ""},
		{"another spelling before choices", `{"Choices":[` + other + `],"choices":[` + exact + `]}`, Reply{Content: "a", FinishReason: "length"}, ""},
		{"only another spelling of choices", `{"Choices":[` + other + `]}`, Reply{}, "response has no choices"},
		{"other spellings inside the choice", `{"choices":[{"message":{"content":"a","Content":"b"},"Message":{"content":"c"},"finish_reason":"length","Finish_Reason":"stop"}]}`, Reply{Content: "a", FinishReason: "length"}, ""},
		{"only another spelling of finish_reason", `{"choices":[{"message":{"content":"a"},"FINISH_REASON":"stop"}]}`, Reply{}, "response's first choice has no finish_reason"},
		{"choices that is no list", `{"choices":{"0":` + exact + `}}`, Reply{}, "response is not a chat completion in JSON"},
		{"a first choice that is no object", `{"choices":["a"]}`, Reply{}, "response is not a chat completion in JSON"},
		{"content that is no string", `{"choices":[{"message":{"content":5},"finish_reason":"stop"}]}`, Reply{}, "response is not a chat completion in JSON"},
		{"a list instead of an object", `[` + exact + `]`, Reply{}, "response is not a chat completion in JSON"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv, _ := serve(t, func(int) (int, string) { return 200, tc.body })
			reply, err := testClient().Complete(context.Background(), srv.URL, nil)
			if tc.wantErr == "" {
				if err != nil || reply != tc.want {
					t.Errorf("reply = %+v, err = %v; want %+v", reply, err, tc.want)
				}
				return
			}
			if err == nil || !strings.HasSuffix(err.Error(), ": "+tc.wantErr) {
				t.Errorf("reply = %+v, err = %v; want the error %q", reply, err, tc.wantErr)
			}
		})
	}
}

func TestStatusesThatFailAtOnce(t *testing.T) {
	// 600 is above the server errors: nothing says a second attempt would differ.
	for _, status := range []int{400, 401, 403, 404, 422, 600} {
		srv, count := serve(t, func(int) (int, string) { return status, `{"error":"bad request body"}` })
		_, err := testClient().Complete(context.Background(), srv.URL, nil)
		if err == nil {
			t.Fatalf("status %d: no error", status)
		}
		if count.Load() != 1 {
			t.Errorf("status %d: %d requests, want 1", status, count.Load())
		}
		if !strings.Contains(err.Error(), "bad request body") || !strings.Contains(err.Error(), "HTTP "+strconv.Itoa(status)) {
			t.Errorf("status %d: error %q lacks the status or the body", status, err)
		}
	}
}

func TestErrorBodyIsCutShortAndStaysOnOneLine(t *testing.T) {
	srv, _ := serve(t, func(int) (int, string) { return 400, "line one\nline two " + strings.Repeat("x", 5000) })
	_, err := testClient().Complete(context.Background(), srv.URL, nil)
	if err == nil {
		t.Fatal("no error")
	}
	if len(err.Error()) > 600 {
		t.Errorf("the error is %d bytes long", len(err.Error()))
	}
	if strings.ContainsAny(err.Error(), "\r\n") {
		t.Errorf("the error spans lines: %q", err)
	}
}

func TestStatusesThatAreRetried(t *testing.T) {
	for _, status := range []int{429, 500, 502, 503, 599} {
		srv, count := serve(t, func(n int) (int, string) {
			if n <= 2 {
				return status, "busy"
			}
			return 200, okReply
		})
		reply, err := testClient().Complete(context.Background(), srv.URL, nil)
		if err != nil {
			t.Fatalf("status %d: %v", status, err)
		}
		if reply.Content != `{"a":1}` {
			t.Errorf("status %d: reply %+v", status, reply)
		}
		if count.Load() != 3 {
			t.Errorf("status %d: %d requests, want 3", status, count.Load())
		}
	}
}

func TestRetriesAreBounded(t *testing.T) {
	srv, count := serve(t, func(int) (int, string) { return 503, "loading model" })
	_, err := testClient().Complete(context.Background(), srv.URL, nil)
	if err == nil {
		t.Fatal("no error")
	}
	if count.Load() != 4 {
		t.Errorf("%d requests, want 4 (one call and three retries)", count.Load())
	}
	if !strings.Contains(err.Error(), "HTTP 503") || !strings.Contains(err.Error(), "after 4 attempts") {
		t.Errorf("error %q", err)
	}
}

func TestTimeoutIsRetried(t *testing.T) {
	var count atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		if count.Add(1) == 1 {
			// Longer than the client waits; ends early once the client hangs up.
			select {
			case <-r.Context().Done():
			case <-time.After(5 * time.Second):
			}
			return
		}
		io.WriteString(w, okReply)
	}))
	defer srv.Close()
	c := testClient()
	c.Timeout = 100 * time.Millisecond
	reply, err := c.Complete(context.Background(), srv.URL, nil)
	if err != nil {
		t.Fatal(err)
	}
	if reply.FinishReason != "stop" || count.Load() != 2 {
		t.Errorf("reply %+v after %d requests, want the second request to succeed", reply, count.Load())
	}
}

func TestNetworkErrorIsRetried(t *testing.T) {
	var count atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		if count.Add(1) == 1 {
			conn, _, err := w.(http.Hijacker).Hijack()
			if err == nil {
				conn.Close()
			}
			return
		}
		io.WriteString(w, okReply)
	}))
	defer srv.Close()
	if _, err := testClient().Complete(context.Background(), srv.URL, nil); err != nil {
		t.Fatal(err)
	}
	if count.Load() != 2 {
		t.Errorf("%d requests, want 2", count.Load())
	}
}

func TestUnreachableServerFailsWithTheEndpoint(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	endpoint := srv.URL
	srv.Close()
	_, err := testClient().Complete(context.Background(), endpoint, nil)
	if err == nil {
		t.Fatal("no error")
	}
	if !strings.HasPrefix(err.Error(), "POST "+endpoint+"/chat/completions: ") || !strings.Contains(err.Error(), "after 4 attempts") {
		t.Errorf("error %q", err)
	}
}

// failingDials is a client whose every connection attempt ends with err, as the dialer reports a failed lookup; no packet is sent.
func failingDials(err error) (*Client, *atomic.Int64) {
	var dials atomic.Int64
	c := testClient()
	c.HTTP = &http.Client{Transport: &http.Transport{
		DialContext: func(context.Context, string, string) (net.Conn, error) {
			dials.Add(1)
			return nil, &net.OpError{Op: "dial", Net: "tcp", Err: err}
		},
	}}
	return c, &dials
}

func TestLookupFailureIsRetriedOnlyWhenItSaysItIsTemporary(t *testing.T) {
	const endpoint = "http://models.example.invalid/v1"
	// Neither says of itself that it is temporary or a timeout, whatever else it says.
	final := map[string]*net.DNSError{
		"a name that does not exist":  {Err: "no such host", Name: "models.example.invalid", IsNotFound: true},
		"a failure of no stated kind": {Err: "server failure", Name: "models.example.invalid"},
	}
	for name, dnsErr := range final {
		c, dials := failingDials(dnsErr)
		// A retry would wait this long, so a retried call shows as a timeout.
		c.Backoff = time.Hour
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		_, err := c.Complete(ctx, endpoint, nil)
		if want := "POST " + endpoint + "/chat/completions: dial tcp: lookup models.example.invalid: " + dnsErr.Err; err == nil || err.Error() != want {
			t.Errorf("%s: err = %v, want %q", name, err, want)
		}
		if ctx.Err() != nil || dials.Load() != 1 {
			t.Errorf("%s: %d connection attempts (context: %v), want 1: the answer would be the same a moment later", name, dials.Load(), ctx.Err())
		}
		cancel()
	}

	// A lookup that failed for now is tried again, to the end of the retries.
	later := map[string]*net.DNSError{
		"a temporary failure": {Err: "server misbehaving", Name: "models.example.invalid", IsTemporary: true},
		"a timeout":           {Err: "i/o timeout", Name: "models.example.invalid", IsTimeout: true},
	}
	for name, dnsErr := range later {
		c, dials := failingDials(dnsErr)
		_, err := c.Complete(context.Background(), endpoint, nil)
		if err == nil || !strings.Contains(err.Error(), dnsErr.Err) || !strings.HasSuffix(err.Error(), "(after 4 attempts)") {
			t.Errorf("%s: err = %v, want the lookup's error after 4 attempts", name, err)
		}
		if dials.Load() != 4 {
			t.Errorf("%s: %d connection attempts, want 4", name, dials.Load())
		}
	}
}

func TestCertificateFailureIsNotRetried(t *testing.T) {
	var connections atomic.Int64
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, okReply)
	}))
	// The handshake fails before any request, so attempts are counted as connections.
	srv.Config.ConnState = func(_ net.Conn, state http.ConnState) {
		if state == http.StateNew {
			connections.Add(1)
		}
	}
	srv.Config.ErrorLog = log.New(io.Discard, "", 0)
	srv.StartTLS()
	defer srv.Close()

	// The client trusts the system's roots, not the test server's certificate.
	c := testClient()
	_, err := c.Complete(context.Background(), srv.URL+"/v1", []byte(`{"model":"m"}`))
	if err == nil {
		t.Fatal("no error from a server whose certificate is not trusted")
	}
	if !strings.Contains(err.Error(), "certificate") {
		t.Errorf("error %q does not name the certificate", err)
	}
	if strings.Contains(err.Error(), "attempts") {
		t.Errorf("error %q: the call was retried", err)
	}
	if got := connections.Load(); got != 1 {
		t.Errorf("%d connections, want 1: a certificate that is refused once is refused again", got)
	}

	// The same server answers a client that trusts it: only the certificate stood in the way.
	c.HTTP = srv.Client()
	if reply, err := c.Complete(context.Background(), srv.URL+"/v1", []byte(`{"model":"m"}`)); err != nil || reply.FinishReason != "stop" {
		t.Errorf("with a trusting client: reply %+v, err %v", reply, err)
	}
}

func TestErrorsThatCannotSucceedLaterAreNotRetried(t *testing.T) {
	// A plain HTTP server behind an https address: the handshake can never succeed.
	plain, count := serve(t, func(int) (int, string) { return 200, okReply })
	cases := map[string]string{
		"an unsupported scheme":                  "ftp://127.0.0.1/v1",
		"a request that cannot be built":         "http://127.0.0.1\x7f/v1",
		"a plain server behind an https address": "https://" + strings.TrimPrefix(plain.URL, "http://"),
	}
	for name, endpoint := range cases {
		t.Run(name, func(t *testing.T) {
			c := testClient()
			// A retry would wait this long, so a retried call shows as a timeout.
			c.Backoff = time.Hour
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()
			_, err := c.Complete(ctx, endpoint, nil)
			if err == nil {
				t.Fatal("no error")
			}
			if ctx.Err() != nil || strings.Contains(err.Error(), "attempts") {
				t.Errorf("the call was retried: %v", err)
			}
		})
	}
	if count.Load() != 0 {
		t.Errorf("%d requests reached the plain server's handler", count.Load())
	}
}

func TestRedirectIsNotFollowed(t *testing.T) {
	var elsewhere atomic.Int64
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		elsewhere.Add(1)
		io.WriteString(w, okReply)
	}))
	defer other.Close()
	for _, status := range []int{301, 302, 307, 308} {
		var count atomic.Int64
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.Copy(io.Discard, r.Body)
			count.Add(1)
			w.Header().Set("Location", other.URL+"/chat/completions")
			w.WriteHeader(status)
		}))
		_, err := testClient().Complete(context.Background(), srv.URL, []byte(`{"model":"m"}`))
		srv.Close()
		if err == nil || !strings.Contains(err.Error(), "redirects are not followed") {
			t.Errorf("status %d: err = %v", status, err)
		}
		if count.Load() != 1 {
			t.Errorf("status %d: %d requests, want 1", status, count.Load())
		}
	}
	if elsewhere.Load() != 0 {
		t.Errorf("the redirect target received %d requests", elsewhere.Load())
	}
}

// paddedReply is a valid completion of exactly size bytes.
func paddedReply(size int) string {
	const head, tail = `{"choices":[{"message":{"content":"`, `"},"finish_reason":"stop"}]}`
	return head + strings.Repeat("a", size-len(head)-len(tail)) + tail
}

func TestResponseSizeLimit(t *testing.T) {
	const limit = 8 << 20
	atLimit, count := serve(t, func(int) (int, string) { return 200, paddedReply(limit) })
	reply, err := testClient().Complete(context.Background(), atLimit.URL, nil)
	if err != nil {
		t.Fatalf("a response of exactly 8 MiB: %v", err)
	}
	if len(reply.Content) != limit-63 {
		t.Errorf("content of %d bytes", len(reply.Content))
	}
	if count.Load() != 1 {
		t.Errorf("%d requests, want 1", count.Load())
	}

	over, count := serve(t, func(int) (int, string) { return 200, paddedReply(limit + 1) })
	_, err = testClient().Complete(context.Background(), over.URL, nil)
	if err == nil || !strings.Contains(err.Error(), "response is larger than 8388608 bytes") {
		t.Fatalf("a response one byte over the limit: err = %v", err)
	}
	if count.Load() != 1 {
		t.Errorf("%d requests, want 1: an oversized response is not retried", count.Load())
	}
}

func TestCancelEndsTheBackoff(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	answered := make(chan struct{}, 1)
	srv, count := serve(t, func(int) (int, string) {
		answered <- struct{}{}
		return 503, "busy"
	})
	c := testClient()
	c.Backoff = time.Hour
	done := make(chan error, 1)
	go func() {
		_, err := c.Complete(ctx, srv.URL, nil)
		done <- err
	}()
	<-answered
	// Long enough for the 503 to arrive, so the cancel lands in the wait before the retry.
	time.Sleep(200 * time.Millisecond)
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Errorf("err = %v, want context.Canceled", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Complete did not return after the cancel")
	}
	if count.Load() != 1 {
		t.Errorf("%d requests, want 1", count.Load())
	}
}

func TestHideResponseTextKeepsTheServersWordsOutOfErrors(t *testing.T) {
	// A server can repeat the prompt in what it answers, and a prompt can hold a document.
	const echoed = "PROMPT-ECHO-5561"
	cases := []struct {
		name   string
		status int
		body   string
		want   string
	}{
		{"a refused request", 400, `{"error":"cannot use ` + echoed + `"}`, "HTTP 400"},
		{"a failing server", 503, echoed, "HTTP 503 (after 4 attempts)"},
		{"a member twice, named by the prompt", 200, `{"choices":[{"message":{"content":"a"},"finish_reason":"stop"}],"` + echoed + `":1,"` + echoed + `":2}`, "response has a member twice"},
		{"no completion", 200, `{"` + echoed + `":true}`, "response has no choices"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv, _ := serve(t, func(int) (int, string) { return tc.status, tc.body })
			quiet := testClient()
			quiet.HideResponseText = true
			_, err := quiet.Complete(context.Background(), srv.URL, nil)
			if want := "POST " + srv.URL + "/chat/completions: " + tc.want; err == nil || err.Error() != want {
				t.Fatalf("err = %v, want %q", err, want)
			}
		})
	}
	// A reply is read as before.
	srv, _ := serve(t, func(int) (int, string) { return 200, okReply })
	quiet := testClient()
	quiet.HideResponseText = true
	if reply, err := quiet.Complete(context.Background(), srv.URL, nil); err != nil || reply.Content != `{"a":1}` {
		t.Errorf("reply = %+v, %v", reply, err)
	}
}

func TestHideResponseTextKeepsNoConnectionForTheNextRequest(t *testing.T) {
	// connections counts the connections three requests in a row arrive on, and how many of the requests asked for theirs to be closed.
	connections := func(t *testing.T, c *Client) (count, closing int) {
		t.Helper()
		var opened, asked atomic.Int64
		srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.Copy(io.Discard, r.Body)
			if r.Close {
				asked.Add(1)
			}
			io.WriteString(w, okReply)
		}))
		srv.Config.ConnState = func(_ net.Conn, state http.ConnState) {
			if state == http.StateNew {
				opened.Add(1)
			}
		}
		srv.Start()
		defer srv.Close()
		for range 3 {
			if _, err := c.Complete(context.Background(), srv.URL, nil); err != nil {
				t.Fatal(err)
			}
		}
		return int(opened.Load()), int(asked.Load())
	}
	quiet := testClient()
	quiet.HideResponseText = true
	// What a server writes on an idle connection is logged by the transport itself: there is none.
	if count, closing := connections(t, quiet); count != 3 || closing != 3 {
		t.Errorf("with HideResponseText: %d connections for 3 requests, %d of them asking for theirs to be closed; want 3 and 3", count, closing)
	}
	if count, closing := connections(t, testClient()); count != 1 || closing != 0 {
		t.Errorf("without it: %d connections for 3 requests, %d of them asking for theirs to be closed; want the one connection reused", count, closing)
	}
}

// rawServer answers every request with these bytes, whatever they are, and closes the connection.
func rawServer(t *testing.T, response string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		conn, _, err := w.(http.Hijacker).Hijack()
		if err != nil {
			return
		}
		io.WriteString(conn, response)
		conn.Close()
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestHideResponseTextGivesEveryFailedRoundTripAFixedMessage(t *testing.T) {
	// The transport quotes a status line or a header's value in its own errors.
	const echoed = "PROMPT-ECHO-5561"
	quiet := func() *Client {
		c := testClient()
		c.HideResponseText = true
		return c
	}
	failed := func(t *testing.T, c *Client, endpoint string, want ...string) {
		t.Helper()
		_, err := c.Complete(context.Background(), endpoint, nil)
		for _, message := range want {
			if err != nil && err.Error() == "POST "+endpoint+"/chat/completions: "+message {
				return
			}
		}
		t.Errorf("err = %v, want POST %s/chat/completions: and one of %q", err, endpoint, want)
	}

	malformed := []struct {
		name     string
		response string
		// quoted is set where the transport's own message repeats the server's bytes.
		quoted bool
	}{
		{"a status line that is none", echoed + "\r\n\r\n", true},
		{"a status code that is none", "HTTP/1.1 " + echoed + " OK\r\n\r\n", true},
		{"a transfer encoding the client does not know", "HTTP/1.1 200 OK\r\nTransfer-Encoding: " + echoed + "\r\n\r\n{}", true},
		{"a content length that is none", "HTTP/1.1 200 OK\r\nContent-Length: " + echoed + "\r\n\r\n{}", true},
		{"a chunk length that is none", "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + echoed + "\r\n", false},
	}
	for _, tc := range malformed {
		t.Run(tc.name, func(t *testing.T) {
			srv := rawServer(t, tc.response)
			failed(t, quiet(), srv.URL, "response malformed")
			// Without the setting the transport's own message is shown, as before.
			_, err := testClient().Complete(context.Background(), srv.URL, nil)
			if err == nil || strings.Contains(err.Error(), "response malformed") || (tc.quoted && !strings.Contains(err.Error(), echoed)) {
				t.Errorf("without HideResponseText: err = %v, want the transport's message", err)
			}
		})
	}

	t.Run("a connection closed without an answer", func(t *testing.T) {
		// Closed with the request unread or read, the client sees an end of file or a reset.
		failed(t, quiet(), rawServer(t, "").URL, "connection closed (after 4 attempts)", "connection failed (after 4 attempts)")
	})
	t.Run("a response cut off in its body", func(t *testing.T) {
		failed(t, quiet(), rawServer(t, "HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{\""+echoed).URL, "connection closed (after 4 attempts)", "connection failed (after 4 attempts)")
	})
	t.Run("no server", func(t *testing.T) {
		srv := httptest.NewServer(http.NotFoundHandler())
		endpoint := srv.URL
		srv.Close()
		failed(t, quiet(), endpoint, "connection failed (after 4 attempts)")
	})
	t.Run("a server that does not answer in time", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.Copy(io.Discard, r.Body)
			select {
			case <-r.Context().Done():
			case <-time.After(5 * time.Second):
			}
		}))
		defer srv.Close()
		c := quiet()
		c.Timeout, c.Retries = 100*time.Millisecond, 1
		failed(t, c, srv.URL, "timed out (after 2 attempts)")
	})
	t.Run("a name that does not resolve", func(t *testing.T) {
		c, _ := failingDials(&net.DNSError{Err: "no such host", Name: echoed + ".example.invalid", IsNotFound: true})
		c.HideResponseText = true
		failed(t, c, "http://models.example.invalid/v1", "lookup failed")
	})
	t.Run("a certificate that is not trusted", func(t *testing.T) {
		srv := httptest.NewUnstartedServer(http.NotFoundHandler())
		srv.Config.ErrorLog = log.New(io.Discard, "", 0)
		srv.StartTLS()
		defer srv.Close()
		failed(t, quiet(), srv.URL, "certificate verification failed")
	})
	t.Run("a request that cannot be sent", func(t *testing.T) {
		failed(t, quiet(), "ftp://127.0.0.1/v1", "request failed")
	})
}
