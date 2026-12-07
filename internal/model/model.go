// Package model calls an OpenAI-compatible chat endpoint with a JSON Schema as the response format.
package model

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
	"sync/atomic"
	"time"

	"github.com/cristiangirlea/datagen/internal/schema"
)

const (
	defaultRetries = 3
	defaultBackoff = time.Second
	defaultTimeout = 10 * time.Minute
	defaultMaxBody = 8 << 20
	excerptBytes   = 300
)

// DefaultTemplateKwargs turns reasoning off; each model family reads its own key. No recipe can change it.
const DefaultTemplateKwargs = `{"enable_thinking":false,"reasoning_effort":"low"}`

// Message is one chat message.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// Request is one schema-constrained completion.
type Request struct {
	Model       string
	Messages    []Message
	Temperature *float64
	TopP        *float64
	MaxTokens   int
	Seed        int64
	SchemaName  string
	Schema      json.RawMessage
}

type wireRequest struct {
	Model              string          `json:"model"`
	Messages           []Message       `json:"messages"`
	Temperature        *float64        `json:"temperature,omitempty"`
	TopP               *float64        `json:"top_p,omitempty"`
	MaxTokens          int             `json:"max_tokens"`
	Seed               int64           `json:"seed"`
	ResponseFormat     wireFormat      `json:"response_format"`
	ChatTemplateKwargs json.RawMessage `json:"chat_template_kwargs"`
}

type wireFormat struct {
	Type       string         `json:"type"`
	JSONSchema wireJSONSchema `json:"json_schema"`
}

type wireJSONSchema struct {
	Name   string          `json:"name"`
	Strict bool            `json:"strict"`
	Schema json.RawMessage `json:"schema"`
}

// Body is the exact request body; the cache key is computed from these bytes.
func (r Request) Body() ([]byte, error) {
	return json.Marshal(wireRequest{
		Model:       r.Model,
		Messages:    r.Messages,
		Temperature: r.Temperature,
		TopP:        r.TopP,
		MaxTokens:   r.MaxTokens,
		Seed:        r.Seed,
		ResponseFormat: wireFormat{
			Type:       "json_schema",
			JSONSchema: wireJSONSchema{Name: r.SchemaName, Strict: true, Schema: r.Schema},
		},
		ChatTemplateKwargs: json.RawMessage(DefaultTemplateKwargs),
	})
}

// Reply is the part of the response a record is built from.
type Reply struct {
	Content      string
	FinishReason string
}

// Client is safe for concurrent use once its fields are set.
type Client struct {
	HTTP    *http.Client
	Retries int
	Backoff time.Duration
	Timeout time.Duration
	MaxBody int64
	// HideResponseText keeps the server's own words out of an error: a server can repeat the prompt in them, and a qa prompt holds a document.
	// Every error of an attempt is then one of a fixed set of messages.
	HideResponseText bool
}

// NewClient sends no credentials, follows no redirect and uses no proxy.
func NewClient() *Client {
	return &Client{
		HTTP: &http.Client{
			// No Proxy field: the request body goes to the endpoint's host and nowhere else.
			Transport: &http.Transport{
				DialContext:         (&net.Dialer{Timeout: 30 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
				TLSHandshakeTimeout: 10 * time.Second,
				MaxIdleConnsPerHost: 32,
				IdleConnTimeout:     90 * time.Second,
			},
			// A redirect would carry the prompt to another host.
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
		Retries: defaultRetries,
		Backoff: defaultBackoff,
		Timeout: defaultTimeout,
		MaxBody: defaultMaxBody,
	}
}

// Complete retries timeouts, connection errors, 429 and 500 to 599; any other failure is final.
func (c *Client) Complete(ctx context.Context, endpoint string, body []byte) (Reply, error) {
	target := endpoint + "/chat/completions"
	for attempt := 0; ; attempt++ {
		reply, retry, err := c.attempt(ctx, target, body)
		if err == nil {
			return reply, nil
		}
		if ctx.Err() != nil {
			return Reply{}, ctx.Err()
		}
		if !retry {
			return Reply{}, fmt.Errorf("POST %s: %w", target, err)
		}
		if attempt >= c.Retries {
			return Reply{}, fmt.Errorf("POST %s: %w (after %d attempts)", target, err, attempt+1)
		}
		if err := sleep(ctx, c.Backoff<<attempt); err != nil {
			return Reply{}, err
		}
	}
}

func (c *Client) attempt(ctx context.Context, target string, body []byte) (reply Reply, retry bool, err error) {
	ctx, cancel := context.WithTimeout(ctx, c.Timeout)
	defer cancel()
	// Set by the first byte of a response: what fails after it is the response, not the connection.
	var answered atomic.Bool
	if c.HideResponseText {
		ctx = httptrace.WithClientTrace(ctx, &httptrace.ClientTrace{GotFirstResponseByte: func() { answered.Store(true) }})
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, target, bytes.NewReader(body))
	if err != nil {
		return Reply{}, false, c.plain(err, false)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	// No connection is kept idle: what a server writes on one, the standard library logs to stderr itself, past every error here.
	req.Close = c.HideResponseText
	resp, err := c.HTTP.Do(req)
	if err != nil {
		// The URL is already in the caller's message.
		if urlErr, ok := errors.AsType[*url.Error](err); ok {
			err = urlErr.Err
		}
		return Reply{}, retryable(err), c.plain(err, answered.Load())
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		excerpt, _ := io.ReadAll(io.LimitReader(resp.Body, excerptBytes))
		retry = resp.StatusCode == http.StatusTooManyRequests || (resp.StatusCode >= 500 && resp.StatusCode <= 599)
		if resp.StatusCode >= 300 && resp.StatusCode < 400 {
			return Reply{}, false, fmt.Errorf("HTTP %d: redirects are not followed", resp.StatusCode)
		}
		if c.HideResponseText {
			return Reply{}, retry, fmt.Errorf("HTTP %d", resp.StatusCode)
		}
		return Reply{}, retry, fmt.Errorf("HTTP %d: %q", resp.StatusCode, excerpt)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, c.MaxBody+1))
	if err != nil {
		return Reply{}, retryable(err), c.plain(err, true)
	}
	if int64(len(data)) > c.MaxBody {
		return Reply{}, false, fmt.Errorf("response is larger than %d bytes", c.MaxBody)
	}
	reply, err = readEnvelope(data)
	// The one envelope error that quotes the response: the path of the member.
	if _, duplicate := errors.AsType[*schema.DuplicateError](err); duplicate && c.HideResponseText {
		err = errors.New("response has a member twice")
	}
	return reply, false, err
}

// plain is an error of the round trip as the caller may show it. The transport's own message can quote the response, a header's value or the status line: with HideResponseText it is replaced by one of these.
func (c *Client) plain(err error, answered bool) error {
	if !c.HideResponseText {
		return err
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
	case answered:
		return errors.New("response malformed")
	}
	return errors.New("request failed")
}

var errNotACompletion = errors.New("response is not a chat completion in JSON")

// kind is the JSON type of a member the client reads; the zero value is a member that is absent.
type kind int

const (
	absent kind = iota
	null
	text
	object
	array
	other
)

// kindOf reads the type off a value's first token.
func kindOf(first []byte) kind {
	switch first[0] {
	case 'n':
		return null
	case '"':
		return text
	case '{':
		return object
	case '[':
		return array
	}
	return other
}

// envelope is all that one pass over a response keeps: the types of the members the client reads, and the first choice's two values.
type envelope struct {
	root, choices kind
	count         int
	// Of the first choice.
	choice, message, content, finish kind
	contentText, finishText          string
	// laterMalformed is set by a choice after the first that is no object, or has a known member of another type.
	laterMalformed bool
}

// visit keeps what the value at this path says; members are matched by their exact names.
func (e *envelope) visit(path []schema.Step, first []byte) error {
	k := kindOf(first)
	member := func(i int, name string) bool { return !path[i].InArray && string(path[i].Name) == name }
	if len(path) == 0 {
		e.root = k
		return nil
	}
	if !member(0, "choices") {
		return nil
	}
	if len(path) == 1 {
		e.choices = k
		return nil
	}
	if !path[1].InArray {
		return nil
	}
	isFirst := path[1].Index == 0
	stringOrNull := k == text || k == null
	// Called for the first choice's two strings only: nothing else is decoded.
	value := func() (s string) {
		if k == text {
			json.Unmarshal(first, &s)
		}
		return s
	}
	switch {
	case len(path) == 2:
		e.count = path[1].Index + 1
		if isFirst {
			e.choice = k
		} else if k != object {
			e.laterMalformed = true
		}
	case len(path) == 3 && member(2, "message"):
		if isFirst {
			e.message = k
		} else if k != object {
			e.laterMalformed = true
		}
	case len(path) == 3 && member(2, "finish_reason"):
		if isFirst {
			e.finish, e.finishText = k, value()
		} else if !stringOrNull {
			e.laterMalformed = true
		}
	case len(path) == 4 && member(2, "message") && member(3, "content"):
		if isFirst {
			e.content, e.contentText = k, value()
		} else if !stringOrNull {
			e.laterMalformed = true
		}
	}
	return nil
}

// readEnvelope scans the response once. A member that appears twice is an error, not the last of the two, and an envelope that is not a completion is an error, so it is never cached as a reply.
// The envelope is not a record: the number range and the depth limit are not for it.
func readEnvelope(data []byte) (Reply, error) {
	var e envelope
	if err := schema.Scan(data, e.visit); err != nil {
		if _, duplicate := errors.AsType[*schema.DuplicateError](err); duplicate {
			return Reply{}, fmt.Errorf("response: %w", err)
		}
		return Reply{}, errNotACompletion
	}
	absentOrNull := func(k kind) bool { return k == absent || k == null }
	switch {
	case e.root != object:
		return Reply{}, errNotACompletion
	case absentOrNull(e.choices):
		return Reply{}, errors.New("response has no choices")
	case e.choices != array:
		return Reply{}, errNotACompletion
	case e.count == 0:
		return Reply{}, errors.New("response has no choices")
	case e.choice == null:
		return Reply{}, errors.New("response's first choice is null")
	case e.choice != object:
		return Reply{}, errNotACompletion
	case absentOrNull(e.message):
		return Reply{}, errors.New("response's first choice has no message")
	case e.message != object:
		return Reply{}, errNotACompletion
	case !absentOrNull(e.finish) && e.finish != text:
		return Reply{}, errNotACompletion
	case e.finishText == "":
		return Reply{}, errors.New("response's first choice has no finish_reason")
	case !absentOrNull(e.content) && e.content != text:
		return Reply{}, errNotACompletion
	// Only the first choice is used, but a response with a malformed one after it is not a completion either.
	case e.laterMalformed:
		return Reply{}, errNotACompletion
	}
	return Reply{Content: e.contentText, FinishReason: e.finishText}, nil
}

// retryable reports whether a second attempt could succeed: a timeout or a broken connection.
func retryable(err error) bool {
	// A dial error can wrap this one, and the certificate will not change between attempts.
	if _, ok := errors.AsType[*tls.CertificateVerificationError](err); ok {
		return false
	}
	// A lookup is asked again only when the resolver calls its failure temporary or a timeout: any other answer would be the same.
	if dnsErr, ok := errors.AsType[*net.DNSError](err); ok {
		return dnsErr.IsTemporary || dnsErr.IsTimeout
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	if netErr, ok := errors.AsType[net.Error](err); ok && netErr.Timeout() {
		return true
	}
	if _, ok := errors.AsType[*net.OpError](err); ok {
		return true
	}
	// A server that closes the connection mid-response.
	return errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF)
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
