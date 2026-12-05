// Package recipe reads a recipe file and refuses anything it cannot run, before any model call.
package recipe

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net/url"
	"os"
	"reflect"
	"regexp"
	"slices"
	"strings"

	"github.com/cristiangirlea/datagen/internal/schema"
)

// MaxRecords bounds one run: a cache key per record is held in memory until the dataset is written.
const MaxRecords = 100_000

// Both go into the manifest, which a later run reads back only up to a fixed size.
const (
	maxModelIDBytes  = 256
	maxEndpointBytes = 2048
)

// Model names the model; the file hash is stated by the recipe, never computed here.
type Model struct {
	ID         string `json:"id"`
	FileSHA256 string `json:"file_sha256"`
}

// Sampling is sent as written; an omitted temperature or top_p is left to the server.
type Sampling struct {
	Temperature *float64 `json:"temperature"`
	TopP        *float64 `json:"top_p"`
	MaxTokens   int      `json:"max_tokens"`
}

// Recipe is a validated recipe file.
type Recipe struct {
	Kind     string              `json:"kind"`
	Name     string              `json:"name"`
	Endpoint string              `json:"endpoint"`
	Model    Model               `json:"model"`
	Sampling Sampling            `json:"sampling"`
	Seed     int64               `json:"seed"`
	System   string              `json:"system"`
	Prompt   string              `json:"prompt"`
	Inputs   []map[string]string `json:"inputs"`
	PerInput *int                `json:"per_input"`
	Schema   json.RawMessage     `json:"schema"`

	// Hash is the SHA-256 of the file's bytes, as the manifest records it.
	Hash string `json:"-"`

	compiled *schema.Schema
	perInput int
}

var (
	namePattern   = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)
	sha256Pattern = regexp.MustCompile(`^[0-9a-fA-F]{64}$`)
	placeholder   = regexp.MustCompile(`\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}`)
)

// Load reads and validates a recipe file.
func Load(path string) (*Recipe, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("recipe: %w", err)
	}
	r, err := Parse(data)
	if err != nil {
		return nil, fmt.Errorf("recipe %s: %w", path, err)
	}
	return r, nil
}

// Parse validates the whole recipe, so a run never fails on it halfway.
func Parse(data []byte) (*Recipe, error) {
	sum := sha256.Sum256(data)
	r := &Recipe{Hash: hex.EncodeToString(sum[:])}
	// Editors on Windows add a byte order mark that the JSON decoder refuses.
	text := bytes.TrimPrefix(data, []byte("\xef\xbb\xbf"))
	dec := json.NewDecoder(bytes.NewReader(text))
	dec.DisallowUnknownFields()
	if err := dec.Decode(r); err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errors.New("more than one JSON value in the file")
	}
	// The decoder above keeps the last of two members with one name; this one refuses them.
	value, err := schema.Decode(text)
	if err != nil {
		return nil, err
	}
	if err := exactNames(value); err != nil {
		return nil, err
	}
	if err := r.validate(); err != nil {
		return nil, err
	}
	return r, nil
}

// exactNames refuses a member the decoder matched to a field without regard to case, such as "SEED" beside "seed".
func exactNames(value any) error {
	root, _ := value.(map[string]any)
	model, _ := root["model"].(map[string]any)
	sampling, _ := root["sampling"].(map[string]any)
	for _, object := range []struct {
		members map[string]any
		fields  reflect.Type
	}{{root, reflect.TypeFor[Recipe]()}, {model, reflect.TypeFor[Model]()}, {sampling, reflect.TypeFor[Sampling]()}} {
		documented := map[string]bool{}
		for field := range object.fields.Fields() {
			if name := field.Tag.Get("json"); name != "" && name != "-" {
				documented[name] = true
			}
		}
		// Sorted, so the same recipe always reports the same member.
		for _, name := range slices.Sorted(maps.Keys(object.members)) {
			if !documented[name] {
				return fmt.Errorf("unknown field %q", name)
			}
		}
	}
	return nil
}

func (r *Recipe) validate() error {
	switch r.Kind {
	case "record":
	case "qa", "task":
		return fmt.Errorf("kind %s is not built yet", r.Kind)
	case "":
		return errors.New("kind is missing")
	default:
		return fmt.Errorf("unknown kind %q", r.Kind)
	}
	if !namePattern.MatchString(r.Name) {
		return errors.New("name must be 1 to 64 letters, digits, '_' or '-'")
	}
	endpoint, err := cleanEndpoint(r.Endpoint)
	if err != nil {
		return err
	}
	r.Endpoint = endpoint
	if r.Model.ID == "" {
		return errors.New("model.id is missing")
	}
	if len(r.Model.ID) > maxModelIDBytes {
		return fmt.Errorf("model.id must be at most %d bytes", maxModelIDBytes)
	}
	// Required: without it another model behind the same endpoint and id would reuse cached replies.
	if r.Model.FileSHA256 == "" {
		return errors.New("model.file_sha256 is missing: state the SHA-256 of the model file")
	}
	if !sha256Pattern.MatchString(r.Model.FileSHA256) {
		return errors.New("model.file_sha256 must be 64 hex characters")
	}
	// One spelling, so the case of the hash does not change the cache key.
	r.Model.FileSHA256 = strings.ToLower(r.Model.FileSHA256)
	if r.Sampling.MaxTokens <= 0 {
		return errors.New("sampling.max_tokens must be positive")
	}
	if t := r.Sampling.Temperature; t != nil && *t < 0 {
		return errors.New("sampling.temperature must not be negative")
	}
	if p := r.Sampling.TopP; p != nil && (*p <= 0 || *p > 1) {
		return errors.New("sampling.top_p must be above 0 and at most 1")
	}
	r.perInput = 1
	if r.PerInput != nil {
		r.perInput = *r.PerInput
	}
	if r.perInput < 0 {
		return errors.New("per_input must not be negative")
	}
	if r.Inputs == nil {
		r.Inputs = []map[string]string{{}}
	}
	// Each factor first, so the product cannot overflow.
	if len(r.Inputs) > MaxRecords || r.perInput > MaxRecords || int64(len(r.Inputs))*int64(r.perInput) > MaxRecords {
		return fmt.Errorf("more than %d records in one recipe", MaxRecords)
	}
	// Servers read a negative seed as "random" and many keep it in 32 bits.
	if r.Seed < 0 || r.Seed > math.MaxInt32 || r.Seed+int64(r.Records())-1 > math.MaxInt32 {
		return fmt.Errorf("seed must be at least 0 and at most %d for the last record", math.MaxInt32)
	}
	if r.Prompt == "" {
		return errors.New("prompt is missing")
	}
	for i, input := range r.Inputs {
		for _, text := range []string{r.System, r.Prompt} {
			for _, match := range placeholder.FindAllStringSubmatch(text, -1) {
				if _, ok := input[match[1]]; !ok {
					return fmt.Errorf("input %d has no value for {{%s}}", i, match[1])
				}
			}
		}
	}
	if len(r.Schema) == 0 {
		return errors.New("schema is missing")
	}
	compiled, err := schema.Compile(r.Schema)
	if err != nil {
		return err
	}
	r.compiled = compiled
	return nil
}

func cleanEndpoint(raw string) (string, error) {
	if raw == "" {
		return "", errors.New("endpoint is missing")
	}
	if len(raw) > maxEndpointBytes {
		return "", fmt.Errorf("endpoint must be at most %d bytes", maxEndpointBytes)
	}
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return "", errors.New("endpoint must be an absolute http or https URL")
	}
	// The endpoint is written to the manifest and into error messages: it must hold no secret.
	// By its text: after an empty query or fragment the route appended below would land there.
	if u.User != nil || strings.ContainsAny(raw, "?#") {
		return "", errors.New("endpoint must not carry credentials, a query or a fragment")
	}
	// The request goes to <endpoint>/chat/completions: a bare host would miss the API.
	if strings.Trim(u.Path, "/") == "" {
		return "", errors.New("endpoint must include the API base path, such as /v1")
	}
	return strings.TrimRight(raw, "/"), nil
}

// Records is the number of model calls the recipe asks for.
func (r *Recipe) Records() int {
	return len(r.Inputs) * r.perInput
}

// CompiledSchema is the schema every accepted record matches.
func (r *Recipe) CompiledSchema() *schema.Schema {
	return r.compiled
}

// Prompts fills the placeholders for record i; records run input by input, repetition by repetition.
func (r *Recipe) Prompts(i int) (system, user string) {
	input := r.Inputs[i/r.perInput]
	fill := func(text string) string {
		// One pass: a value that itself contains {{x}} is not expanded again.
		return placeholder.ReplaceAllStringFunc(text, func(match string) string {
			return input[placeholder.FindStringSubmatch(match)[1]]
		})
	}
	return fill(r.System), fill(r.Prompt)
}

// SeedFor gives each record its own seed, so repetitions of one prompt differ.
func (r *Recipe) SeedFor(i int) int64 {
	return r.Seed + int64(i)
}
