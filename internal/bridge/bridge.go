// Package bridge calls the bridge's job API (protocol v1) for the two tasks datagen uses: rerank and embed.
package bridge

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptrace"
	"net/url"
	"os"
	"regexp"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
	"unicode"
)

// TokenEnv is the only place the service token comes from: never a recipe, a flag or a file of this tool.
const TokenEnv = "DATAGEN_BRIDGE_TOKEN"

const (
	TaskRerank = "rerank"
	TaskEmbed  = "embed"
)

// The limits of protocol v1; an input beyond them is refused here, before any call.
const (
	MaxRequestBytes = 262144
	MaxTextChars    = 8192
	MaxTotalChars   = 200000
	MaxEmbedTexts   = 32
	MaxDocuments    = 512
)

const (
	maxResponseBytes = 8 << 20
	maxModelBytes    = 128
	// The greatest timeout_ms the bridge takes.
	maxJobTimeout = 300 * time.Second
	minJobTimeout = 100 * time.Millisecond
	// A job's cancel is best effort and must not hold the run up.
	cancelWait = 5 * time.Second
	// A Retry-After beyond a day is a day: it ends the wait for the job long before.
	maxRetryAfter = 24 * 60 * 60
)

// Timing is every wait of the client. The zero value is not usable: start from DefaultTiming.
type Timing struct {
	// JobTimeout is the timeout_ms sent with a job: the bridge ends the job itself after it.
	JobTimeout time.Duration
	// Deadline is how long the client waits for one job, its retries included; then it cancels the job and fails.
	Deadline time.Duration
	// Poll is the pause between two looks at a job.
	Poll time.Duration
	// Retries is how many times a 429 or a 503 is waited out for one request.
	Retries int
	// RetryUnit is what one second of Retry-After lasts; tests shorten it.
	RetryUnit time.Duration
}

// DefaultTiming is what a run uses.
func DefaultTiming() Timing {
	return Timing{JobTimeout: 60 * time.Second, Deadline: 3 * time.Minute, Poll: 250 * time.Millisecond, Retries: 3, RetryUnit: time.Second}
}

func (t Timing) validate() error {
	switch {
	case t.JobTimeout < minJobTimeout || t.JobTimeout > maxJobTimeout:
		return errors.New("bridge job timeout must be from 100ms to 300s")
	case t.Deadline <= 0 || t.Poll <= 0 || t.RetryUnit <= 0 || t.Retries < 0:
		return errors.New("bridge deadline, poll and retry unit must be positive and retries not negative")
	}
	return nil
}

// minTokenLength is what the bridge itself requires of its tokens: a shorter one is not one it gave, and could equal a word the tool shows.
const minTokenLength = 32

// validToken is what a header value can carry without any escaping, and long enough to be one the bridge gave.
func validToken(token string) error {
	if token == "" {
		return errors.New("the bridge token is empty")
	}
	if len(token) < minTokenLength {
		return fmt.Errorf("the bridge token must be at least %d characters, as the bridge requires", minTokenLength)
	}
	for _, c := range []byte(token) {
		if c < 0x21 || c > 0x7e {
			return errors.New("the bridge token must be printable ASCII without spaces")
		}
	}
	return nil
}

// TokenFromEnv reads the service token; a missing or empty one is an error that names the variable and never a value.
func TokenFromEnv() (string, error) {
	token := os.Getenv(TokenEnv)
	if token == "" {
		return "", fmt.Errorf("%s is not set: a recipe with a bridge member needs the bridge's service token in the environment", TokenEnv)
	}
	return token, nil
}

// Client is safe for concurrent use. It sends the token to its endpoint and nowhere else.
type Client struct {
	base string
	// A function, not a string: fmt prints a function as an address, so a client that is formatted by mistake does not show its token.
	token      func() string
	timing     Timing
	http       *http.Client
	cancelWait time.Duration
}

func loopback(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// errNotLoopback is what the dial of a plain http endpoint says when the address it would connect to is on another machine.
var errNotLoopback = errors.New("plain http is refused: the endpoint's host is not on this machine")

// New refuses an endpoint with credentials, plain http to another machine, and a token that is not a header-safe string.
func New(endpoint, token string, timing Timing) (*Client, error) {
	return newClient(endpoint, token, timing, net.DefaultResolver.LookupIPAddr)
}

// newClient is New with the lookup of host names, which a test replaces.
func newClient(endpoint, token string, timing Timing, lookup func(ctx context.Context, host string) ([]net.IPAddr, error)) (*Client, error) {
	u, err := url.Parse(endpoint)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil || strings.ContainsAny(endpoint, "?#") {
		return nil, errors.New("bridge endpoint must be an absolute http or https URL without credentials, a query or a fragment")
	}
	// Plain http would carry the token in clear text across a network.
	if u.Scheme == "http" && !loopback(u.Hostname()) {
		return nil, errors.New("bridge endpoint must be https unless its host is this machine (localhost or a loopback address)")
	}
	if err := validToken(token); err != nil {
		return nil, err
	}
	if err := timing.validate(); err != nil {
		return nil, err
	}
	dialer := &net.Dialer{Timeout: 30 * time.Second}
	dial := dialer.DialContext
	if u.Scheme == "http" {
		dial = loopbackOnly(dialer, lookup)
	}
	return &Client{
		base:       strings.TrimRight(endpoint, "/"),
		token:      func() string { return token },
		timing:     timing,
		cancelWait: cancelWait,
		http: &http.Client{
			// No Proxy field: the token goes to the endpoint's host and nowhere else.
			Transport: &http.Transport{
				DialContext:         dial,
				TLSHandshakeTimeout: 10 * time.Second,
				// The bridge closes the connection after each response.
				DisableKeepAlives: true,
			},
			// A redirect would carry the token to another host.
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
	}, nil
}

// loopbackOnly is a dial that connects to loopback addresses only: the name is resolved here, and the address that is dialled is the one that is checked, so a name that resolves elsewhere is refused before a byte is sent.
func loopbackOnly(dialer *net.Dialer, lookup func(ctx context.Context, host string) ([]net.IPAddr, error)) func(ctx context.Context, network, address string) (net.Conn, error) {
	return func(ctx context.Context, network, address string) (net.Conn, error) {
		host, port, err := net.SplitHostPort(address)
		if err != nil {
			return nil, errNotLoopback
		}
		var ips []net.IPAddr
		if ip := net.ParseIP(host); ip != nil {
			ips = []net.IPAddr{{IP: ip}}
		} else if ips, err = lookup(ctx, host); err != nil {
			return nil, err
		}
		var last error = errNotLoopback
		for _, ip := range ips {
			if !ip.IP.IsLoopback() {
				continue
			}
			conn, err := dialer.DialContext(ctx, network, net.JoinHostPort(ip.IP.String(), port))
			if err == nil {
				return conn, nil
			}
			last = err
		}
		return nil, last
	}
}

// Request is one job: its task and the exact JSON of its input, which a cache keys by.
type Request struct {
	Task  string
	Input json.RawMessage
	// n is the number of documents or texts sent: the result must have as many entries.
	n int
}

// CheckText reports why a text is beyond the limits, in words that quote none of it.
// A rerank query and document, and an embed text, need a character that is not whitespace.
func CheckText(text string, needsContent bool) error {
	switch {
	case text == "":
		return errors.New("is empty")
	case len([]rune(text)) > MaxTextChars:
		return fmt.Errorf("is longer than the bridge's limit of %d characters", MaxTextChars)
	case needsContent && Blank(text):
		return errors.New("has no character but whitespace")
	}
	return nil
}

// Blank is whitespace as the bridge's own check sees it: Unicode's, and the four separators below 0x20 that it adds.
func Blank(text string) bool {
	return strings.TrimFunc(text, func(r rune) bool { return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f) }) == ""
}

func encode(v any) ([]byte, error) {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(b.Bytes(), []byte("\n")), nil
}

func totalChars(texts ...string) int {
	n := 0
	for _, t := range texts {
		n += len([]rune(t))
	}
	return n
}

// NewRerank is the job that scores each document against the query.
func NewRerank(query string, documents []string) (Request, error) {
	if len(documents) < 1 || len(documents) > MaxDocuments {
		return Request{}, fmt.Errorf("a rerank job takes 1 to %d documents", MaxDocuments)
	}
	if err := CheckText(query, true); err != nil {
		return Request{}, fmt.Errorf("the query %w", err)
	}
	for i, d := range documents {
		if err := CheckText(d, true); err != nil {
			return Request{}, fmt.Errorf("document %d %w", i, err)
		}
	}
	if totalChars(query)+totalChars(documents...) > MaxTotalChars {
		return Request{}, fmt.Errorf("a rerank job takes at most %d characters in all", MaxTotalChars)
	}
	input, err := encode(struct {
		Query     string   `json:"query"`
		Documents []string `json:"documents"`
	}{query, documents})
	if err != nil {
		return Request{}, err
	}
	return Request{Task: TaskRerank, Input: input, n: len(documents)}, nil
}

// NewEmbed is the job that embeds each text.
func NewEmbed(texts []string) (Request, error) {
	if len(texts) < 1 || len(texts) > MaxEmbedTexts {
		return Request{}, fmt.Errorf("an embed job takes 1 to %d texts", MaxEmbedTexts)
	}
	for i, t := range texts {
		if err := CheckText(t, true); err != nil {
			return Request{}, fmt.Errorf("text %d %w", i, err)
		}
	}
	if totalChars(texts...) > MaxTotalChars {
		return Request{}, fmt.Errorf("an embed job takes at most %d characters in all", MaxTotalChars)
	}
	input, err := encode(struct {
		Texts []string `json:"texts"`
	}{texts})
	if err != nil {
		return Request{}, err
	}
	return Request{Task: TaskEmbed, Input: input, n: len(texts)}, nil
}

// Packer fills embed jobs in order, within the limits of a job: the number of texts, the characters in all and the bytes of the request.
type Packer struct {
	texts, chars, bytes int
}

// The request around the texts, with room for the largest timeout_ms.
const embedOverhead = len(`{"task":"embed","input":{"texts":[]},"timeout_ms":300000}`)

// Add puts the text into the job being filled, or reports false when it does not fit: the caller then starts another job with Reset and adds it again.
// The text itself must pass CheckText.
func (p *Packer) Add(text string) bool {
	encoded, _ := encode(text)
	size := len(encoded) + 1
	chars := len([]rune(text))
	if p.texts+1 > MaxEmbedTexts || p.chars+chars > MaxTotalChars || embedOverhead+p.bytes+size > MaxRequestBytes {
		return false
	}
	p.texts, p.chars, p.bytes = p.texts+1, p.chars+chars, p.bytes+size
	return true
}

// Reset starts an empty job.
func (p *Packer) Reset() { *p = Packer{} }

// jobBody is what POST /jobs carries.
func (r Request) jobBody(timeout time.Duration) ([]byte, error) {
	body, err := encode(struct {
		Task      string          `json:"task"`
		Input     json.RawMessage `json:"input"`
		TimeoutMS int64           `json:"timeout_ms"`
	}{r.Task, r.Input, timeout.Milliseconds()})
	if err != nil {
		return nil, err
	}
	if len(body) > MaxRequestBytes {
		return nil, fmt.Errorf("bridge %s: the request is larger than the bridge's limit of %d bytes", r.Task, MaxRequestBytes)
	}
	return body, nil
}

var (
	// The grammar of the bridge's worker: an instance id starts with a letter or a digit.
	jobID = regexp.MustCompile(`^([a-z0-9][a-z0-9-]{0,15}-)?[0-9a-f]{32}$`)
)

// Every error code protocol v1 has, for an HTTP error and for a job. Only a code from this list is ever shown: a bridge's own text, a token or an answer cannot get through it.
var protocolCodes = map[string]bool{
	"unauthorized": true, "not_found": true, "invalid_request": true, "method_not_allowed": true, "body_too_large": true,
	"headers_too_large": true, "request_timeout": true, "capacity_exceeded": true, "service_busy": true, "draining": true,
	"task_failed": true, "result_too_large": true, "deadline_exceeded": true, "service_restarted": true,
	"worker_crashed": true, "worker_start_failed": true,
}

// codeText is a code of the protocol as itself, and any other as a fixed phrase. A code that holds the token is one that the bridge echoed, whatever it looks like.
func (c *Client) codeText(code string) string {
	if protocolCodes[code] && !c.echoes(code) {
		return code
	}
	return "an unknown error code"
}

type response struct {
	status int
	header http.Header
	body   []byte
}

// job is the part of a job the client reads.
type job struct {
	ID     string          `json:"id"`
	Task   string          `json:"task"`
	Status string          `json:"status"`
	Result json.RawMessage `json:"result"`
	Error  *struct {
		Code string `json:"code"`
	} `json:"error"`
}

// progress is what a job has come to, kept for an error that must say it: the job's id and status, the last HTTP status of any request (taken when its headers came), and whether the last submission ended without an answer after the request was written.
type progress struct {
	id, status string
	http       int
	unknown    bool
}

// outcomeUnclear is whether a submission that was written and then answered with this status (0 for none) may nevertheless have been taken. A refusal by the bridge (4xx, 503) leaves no doubt; no answer, a 2xx that gave no job and any other 5xx, a gateway's for one, do.
func outcomeUnclear(status int) bool {
	return status == 0 || status/100 == 2 || (status >= 500 && status != http.StatusServiceUnavailable)
}

// sent is what one request is known to have come to, set while it goes on: the status when the headers arrive, and whether the whole request was written.
type sent struct {
	wrote  atomic.Bool
	status atomic.Int32
}

// What a cancel is known to have done.
const (
	cancelNone      = iota // there was no job to cancel
	cancelAttempted        // a request was tried, and it is not known to have been written
	cancelWritten          // the request was written to the bridge
)

// Do submits the job, waits for it and returns its result. An error names the task and a status or an error code, never the bridge's own words nor any text of the input.
func (c *Client) Do(parent context.Context, r Request) (json.RawMessage, error) {
	body, err := r.jobBody(c.timing.JobTimeout)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(parent, c.timing.Deadline)
	defer cancel()
	var p progress
	result, err := c.run(ctx, r, body, &p)
	if err == nil {
		return result, nil
	}
	// What stopped the run is decided before the cleanup, which can itself take until the deadline.
	stopped, expired := parent.Err(), ctx.Err() != nil
	cancelled := cancelNone
	// Whatever stopped the run, a job the bridge may still be working on is dropped.
	if p.status == "queued" || p.status == "running" || stopped != nil || expired {
		cancelled = c.cancel(parent, p.id)
	}
	switch {
	case stopped != nil:
		return nil, stopped
	case expired:
		what := "status " + p.status
		switch {
		case p.status != "":
		case p.unknown:
			what = "the submission's outcome is unknown"
		default:
			what = "status not submitted"
		}
		text := fmt.Sprintf("bridge %s: no result within %s (%s", r.Task, c.timing.Deadline, what)
		// A status of the 2xx says nothing of why there was no result, unless the answer to the submission never came whole; any other status says it.
		if p.http != 0 && (p.http/100 != 2 || p.unknown) {
			text += ", last HTTP status " + strconv.Itoa(p.http)
		}
		text += ")"
		switch cancelled {
		case cancelWritten:
			text += "; cancel was requested"
		case cancelAttempted:
			text += "; a cancel was attempted"
		}
		return nil, errors.New(text)
	}
	return nil, err
}

// cancel asks the bridge to drop the job, once and without waiting for the answer to matter: the run is failing already. It reports an attempt, and a request only when it is known to have been written.
func (c *Client) cancel(parent context.Context, id string) int {
	if id == "" {
		return cancelNone
	}
	ctx, stop := context.WithTimeout(context.WithoutCancel(parent), c.cancelWait)
	defer stop()
	var a sent
	c.send(ctx, http.MethodPost, "/jobs/"+id+"/cancel", []byte("{}"), &a)
	if a.wrote.Load() {
		return cancelWritten
	}
	return cancelAttempted
}

func (c *Client) run(ctx context.Context, r Request, body []byte, p *progress) (json.RawMessage, error) {
	fail := func(format string, args ...any) error {
		return fmt.Errorf("bridge %s: "+format, append([]any{r.Task}, args...)...)
	}
	resp, retries, err := c.roundTrip(ctx, http.MethodPost, "/jobs", body, p)
	if err != nil {
		if p.unknown {
			return nil, fail("%v; the submission's outcome is unknown", err)
		}
		return nil, fail("%v", err)
	}
	j, err := c.read(r.Task, resp, retries, http.StatusAccepted, "")
	if err != nil {
		// An answer that was whole and gave no job to poll or to cancel, where the bridge may nevertheless have taken the submission: its outcome is unknown.
		if outcomeUnclear(resp.status) {
			p.unknown = true
			if resp.status == http.StatusAccepted {
				err = fmt.Errorf("%w (the response was HTTP %d)", err, resp.status)
			}
			return nil, fmt.Errorf("%w; the submission's outcome is unknown", err)
		}
		return nil, err
	}
	p.id = j.ID
	for {
		p.status = j.Status
		switch j.Status {
		case "succeeded":
			if len(j.Result) == 0 || string(j.Result) == "null" {
				return nil, fail("job succeeded without a result")
			}
			return j.Result, nil
		case "failed", "timed_out", "cancelled":
			if j.Error != nil {
				return nil, fail("job %s (%s)", j.Status, c.codeText(j.Error.Code))
			}
			return nil, fail("job %s", j.Status)
		}
		if err := sleep(ctx, c.timing.Poll); err != nil {
			return nil, err
		}
		resp, retries, err = c.roundTrip(ctx, http.MethodGet, "/jobs/"+j.ID, nil, p)
		if err != nil {
			return nil, fail("%v", err)
		}
		if j, err = c.read(r.Task, resp, retries, http.StatusOK, j.ID); err != nil {
			return nil, err
		}
	}
}

// read checks a response to be the job it should be: its status code, its id and its task.
func (c *Client) read(task string, resp response, retries, wantStatus int, wantID string) (job, error) {
	fail := func(format string, args ...any) (job, error) {
		return job{}, fmt.Errorf("bridge %s: "+format, append([]any{task}, args...)...)
	}
	if resp.status != wantStatus {
		return fail("%s", c.httpProblem(resp, retries))
	}
	var j job
	if err := json.Unmarshal(resp.body, &j); err != nil {
		return fail("the job is malformed")
	}
	switch {
	case !jobID.MatchString(j.ID):
		return fail("the job has an id that is not one the bridge gives")
	case wantID != "" && j.ID != wantID:
		return fail("the job is not the one asked for")
	case j.Task != task:
		return fail("the job is of another task than the one submitted")
	}
	switch j.Status {
	case "queued", "running", "succeeded", "failed", "timed_out", "cancelled":
	default:
		return fail("the job has an unknown status")
	}
	return j, nil
}

// httpProblem is a status and, from the error body, its code when it looks like one: the body's message is never repeated.
func (c *Client) httpProblem(resp response, retries int) string {
	text := "HTTP " + strconv.Itoa(resp.status)
	if resp.status >= 300 && resp.status < 400 {
		return text + " (redirects are not followed)"
	}
	var body struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if json.Unmarshal(resp.body, &body) == nil && body.Error.Code != "" {
		text += " (" + c.codeText(body.Error.Code) + ")"
	}
	if retries > 0 {
		text += " after " + strconv.Itoa(retries) + " retries"
	}
	return text
}

// roundTrip is one request, repeated after the pause Retry-After names while the bridge says it is busy (429) or draining (503), a bounded number of times.
// It returns how many retries it made. A response that is still 429 or 503 after the last retry, or whose Retry-After is longer than the time that is left, is returned as it is for the caller to report.
func (c *Client) roundTrip(ctx context.Context, method, path string, body []byte, p *progress) (response, int, error) {
	for retries := 0; ; retries++ {
		var a sent
		resp, err := c.send(ctx, method, path, body, &a)
		// The status is what the headers said, even when the body that followed never came whole.
		status := int(a.status.Load())
		if status != 0 {
			p.http = status
		}
		if path == "/jobs" {
			// A submission that was written and not answered whole may have been taken: only the bridge knows. An answer that says it was refused (a status that is no 2xx) leaves no doubt.
			p.unknown = err != nil && a.wrote.Load() && outcomeUnclear(status)
		}
		if err != nil {
			if status != 0 {
				err = fmt.Errorf("%w (the response was HTTP %d)", err, status)
			}
			return response{}, retries, err
		}
		if (resp.status != http.StatusTooManyRequests && resp.status != http.StatusServiceUnavailable) || retries >= c.timing.Retries {
			return resp, retries, nil
		}
		wait := retryAfter(resp.header) * c.timing.RetryUnit
		if deadline, ok := ctx.Deadline(); ok && wait > time.Until(deadline) {
			return resp, retries, nil
		}
		if err := sleep(ctx, wait); err != nil {
			return response{}, retries, err
		}
	}
}

// retryAfter is the header's whole seconds; anything that is not a positive number is one second.
func retryAfter(h http.Header) time.Duration {
	n, err := strconv.Atoi(strings.TrimSpace(h.Get("Retry-After")))
	if err != nil || n < 1 {
		n = 1
	}
	return time.Duration(min(n, maxRetryAfter))
}

func (c *Client) send(ctx context.Context, method, path string, body []byte, a *sent) (response, error) {
	var reader io.Reader
	if body != nil {
		reader = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.base+path, reader)
	if err != nil {
		return response{}, errors.New("request failed")
	}
	req.Header.Set("Authorization", "Bearer "+c.token())
	req.Header.Set("Accept", "application/json")
	if body != nil {
		// With the length: a bytes.Reader gives the request its Content-Length, so it is never sent chunked.
		req.Header.Set("Content-Type", "application/json")
	}
	req.Close = true
	trace := &httptrace.ClientTrace{WroteRequest: func(info httptrace.WroteRequestInfo) {
		if info.Err == nil {
			a.wrote.Store(true)
		}
	}}
	resp, err := c.http.Do(req.WithContext(httptrace.WithClientTrace(req.Context(), trace)))
	if err != nil {
		return response{}, plain(err)
	}
	a.status.Store(int32(resp.StatusCode))
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes+1))
	if err != nil {
		return response{}, plain(err)
	}
	if len(data) > maxResponseBytes {
		return response{}, fmt.Errorf("the response is larger than %d bytes", maxResponseBytes)
	}
	return response{status: resp.StatusCode, header: resp.Header, body: data}, nil
}

// plain is a failed round trip as one of a fixed set of messages: the transport's own can quote what a server wrote.
func plain(err error) error {
	if errors.Is(err, errNotLoopback) {
		return errNotLoopback
	}
	_, certificate := errors.AsType[*tls.CertificateVerificationError](err)
	_, lookup := errors.AsType[*net.DNSError](err)
	netErr, isNet := errors.AsType[net.Error](err)
	_, connection := errors.AsType[*net.OpError](err)
	switch {
	case certificate:
		return errors.New("certificate verification failed")
	case lookup:
		return errors.New("lookup failed")
	case errors.Is(err, context.DeadlineExceeded) || (isNet && netErr.Timeout()):
		return errors.New("timed out")
	case errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF):
		return errors.New("connection closed")
	case connection:
		return errors.New("connection failed")
	}
	return errors.New("request failed")
}

func sleep(ctx context.Context, d time.Duration) error {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Holds reports whether bytes that are about to be written hold the token: a caller looks at the final bytes, after any escaping and assembling, since a token can be spelled by them alone.
func (c *Client) Holds(data []byte) bool {
	return bytes.Contains(data, []byte(c.token()))
}

// echoes reports whether the text holds the token: a bridge that repeats what it was sent must not get it into a manifest.
func (c *Client) echoes(text string) bool {
	return strings.Contains(text, c.token())
}

// Rerank checks a result against its request, and refuses one whose stored form holds the token.
func (c *Client) Rerank(r Request, result []byte) (RerankResult, error) {
	ranked, err := r.Rerank(result)
	// What is stored is searched for the token: a bridge that repeats what it was sent can put it into any member that survives the checks.
	if err == nil && c.echoes(string(ranked.JSON())) {
		return RerankResult{}, r.malformed("holds a text it must not")
	}
	return ranked, err
}

// Embed checks a result against its request, and refuses one whose stored form holds the token.
func (c *Client) Embed(r Request, result []byte) (EmbedResult, error) {
	embedded, err := r.Embed(result)
	if err == nil && c.echoes(string(embedded.JSON())) {
		return EmbedResult{}, r.malformed("holds a text it must not")
	}
	return embedded, err
}
