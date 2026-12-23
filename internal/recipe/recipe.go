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
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"

	"github.com/cristiangirlea/datagen/internal/corpus"
	"github.com/cristiangirlea/datagen/internal/qa"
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
// Family is the line of models it comes from: a judge must be of another one than the generator.
type Model struct {
	ID         string `json:"id"`
	FileSHA256 string `json:"file_sha256"`
	Family     string `json:"family"`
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
	Tasks    []Task              `json:"tasks"`

	// The members of kind qa; see qa.go.
	Corpus             string        `json:"corpus"`
	Count              *int          `json:"count"`
	Turns              int           `json:"turns"`
	Categories         []Category    `json:"categories"`
	Unanswerable       *Unanswerable `json:"unanswerable"`
	UnanswerablePrompt string        `json:"unanswerable_prompt"`
	Judge              *Judge        `json:"judge"`
	Bridge             *Bridge       `json:"bridge"`

	// Hash is the SHA-256 of the file's bytes, as the manifest records it.
	Hash string `json:"-"`

	compiled *schema.Schema
	perInput int
	// Of kind qa: the documents, and for every record whether it is the unanswerable kind.
	corpus                               *corpus.Corpus
	unanswerable                         []bool
	answerableSchema, unanswerableSchema qa.ConversationSchema
}

var (
	namePattern   = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)
	sha256Pattern = regexp.MustCompile(`^[0-9a-fA-F]{64}$`)
	placeholder   = regexp.MustCompile(`\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}`)
)

// Load reads and validates a recipe file, and for kind qa the corpus beside it.
func Load(path string) (*Recipe, error) {
	return load(path, os.OpenRoot)
}

// load is Load with the way the folder of a qa recipe is opened, which a test replaces.
func load(path string, openRoot func(folder string) (*os.Root, error)) (*Recipe, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("recipe: %w", err)
	}
	r, err := Parse(data)
	if err != nil {
		return nil, fmt.Errorf("recipe %s: %w", path, err)
	}
	// A record recipe reads nothing beside it: its path is all there is to it.
	if r.Kind != "qa" {
		return r, nil
	}
	// One fixed text, whatever went wrong: neither read puts a word into it.
	misplaced := fmt.Errorf("recipe %s: a qa recipe must be a regular file in its own folder: its corpus is read beside it", path)
	// Split, not cleaned: before the last element the path is the system's to resolve, so "link/../recipe.json" names the file the system opens.
	folder, name := filepath.Split(path)
	if folder == "" {
		folder = "."
	}
	// The folder is opened once: the corpus is read from the one that holds this recipe, whatever the path leads to later.
	root, err := openRoot(folder)
	if err != nil {
		return nil, misplaced
	}
	defer root.Close()
	// A root follows no link out of its folder; other bytes are another file than the one parsed.
	inFolder, err := root.ReadFile(name)
	if err != nil || !bytes.Equal(inFolder, data) {
		return nil, misplaced
	}
	documents, err := corpus.Load(root, r.Corpus)
	if err == nil {
		err = r.SetCorpus(documents)
	}
	if err != nil {
		return nil, fmt.Errorf("recipe %s: corpus %s: %w", path, r.Corpus, err)
	}
	return r, nil
}

// Parse validates the whole recipe, so a run never fails on it halfway. A qa recipe still needs its corpus: Load reads it, SetCorpus takes one.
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
	if err := exactNames(value, reflect.TypeFor[Recipe]()); err != nil {
		return nil, err
	}
	// By presence, not by value: a member written as null is still a member of the file.
	members, _ := value.(map[string]any)
	if r.Kind == "task" && !validTaskText(text) {
		return nil, errors.New("task recipe contains invalid Unicode")
	}
	if err := r.validate(members); err != nil {
		return nil, err
	}
	return r, nil
}

// exactNames refuses a member the decoder matched to a field without regard to case, such as "SEED" beside "seed", in the recipe and in every object below it that has fields.
func exactNames(value any, fields reflect.Type) error {
	for fields.Kind() == reflect.Pointer {
		fields = fields.Elem()
	}
	switch fields.Kind() {
	case reflect.Slice:
		items, _ := value.([]any)
		for _, item := range items {
			if err := exactNames(item, fields.Elem()); err != nil {
				return err
			}
		}
	case reflect.Struct:
		members, _ := value.(map[string]any)
		documented := map[string]reflect.Type{}
		for field := range fields.Fields() {
			if name := field.Tag.Get("json"); name != "" && name != "-" {
				documented[name] = field.Type
			}
		}
		// Sorted, so the same recipe always reports the same member; an object's own members before the ones below it.
		names := slices.Sorted(maps.Keys(members))
		for _, name := range names {
			if _, ok := documented[name]; !ok {
				return fmt.Errorf("unknown field %q", name)
			}
		}
		for _, name := range names {
			if err := exactNames(members[name], documented[name]); err != nil {
				return err
			}
		}
	}
	return nil
}

func (r *Recipe) validate(members map[string]any) error {
	switch r.Kind {
	case "record", "qa", "task":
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
	if err := r.Model.validate("model"); err != nil {
		return err
	}
	if err := r.Sampling.validate("sampling"); err != nil {
		return err
	}
	if r.Kind == "task" {
		return r.validateTasks(members)
	}
	if _, set := members["tasks"]; set {
		return errors.New("tasks is a member of task recipes only")
	}
	if r.Kind == "qa" {
		return r.validateQA(members)
	}
	return r.validateRecord(members)
}

// validate normalises the hash; what names the member in an error ("model", "judge.model").
func (m *Model) validate(what string) error {
	if m.ID == "" {
		return fmt.Errorf("%s.id is missing", what)
	}
	if len(m.ID) > maxModelIDBytes {
		return fmt.Errorf("%s.id must be at most %d bytes", what, maxModelIDBytes)
	}
	// Required: without it another model behind the same endpoint and id would reuse cached replies.
	if m.FileSHA256 == "" {
		return fmt.Errorf("%s.file_sha256 is missing: state the SHA-256 of the model file", what)
	}
	if !sha256Pattern.MatchString(m.FileSHA256) {
		return fmt.Errorf("%s.file_sha256 must be 64 hex characters", what)
	}
	// One spelling, so the case of the hash does not change the cache key.
	m.FileSHA256 = strings.ToLower(m.FileSHA256)
	if m.Family != "" && !namePattern.MatchString(m.Family) {
		return fmt.Errorf("%s.family must be 1 to 64 letters, digits, '_' or '-'", what)
	}
	return nil
}

func (s Sampling) validate(what string) error {
	if s.MaxTokens <= 0 {
		return fmt.Errorf("%s.max_tokens must be positive", what)
	}
	if t := s.Temperature; t != nil && *t < 0 {
		return fmt.Errorf("%s.temperature must not be negative", what)
	}
	if p := s.TopP; p != nil && (*p <= 0 || *p > 1) {
		return fmt.Errorf("%s.top_p must be above 0 and at most 1", what)
	}
	return nil
}

// validSeed checks the seed once the number of records is known.
func (r *Recipe) validSeed() error {
	// Servers read a negative seed as "random" and many keep it in 32 bits.
	if r.Seed < 0 || r.Seed > math.MaxInt32 || r.Seed+int64(r.Records())-1 > math.MaxInt32 {
		return fmt.Errorf("seed must be at least 0 and at most %d for the last record", math.MaxInt32)
	}
	return nil
}

func (r *Recipe) validateRecord(members map[string]any) error {
	for _, name := range []string{"corpus", "count", "turns", "categories", "unanswerable", "unanswerable_prompt", "judge", "bridge"} {
		if _, set := members[name]; set {
			return fmt.Errorf("%s is a member of qa recipes only", name)
		}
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
	if err := r.validSeed(); err != nil {
		return err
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

// Records is the number of records the recipe asks for, each one model call.
func (r *Recipe) Records() int {
	if r.Kind == "task" {
		return len(r.Tasks)
	}
	if r.Kind == "qa" {
		return *r.Count
	}
	return len(r.Inputs) * r.perInput
}

// CompiledSchema checks the model replies of record and task recipes.
func (r *Recipe) CompiledSchema() *schema.Schema {
	return r.compiled
}

// Prompts fills the placeholders for record i; records run input by input, repetition by repetition.
func (r *Recipe) Prompts(i int) (system, user string) {
	if r.Kind == "task" {
		values := map[string]string{"requirement": r.Tasks[i].Requirement}
		return fill(r.System, values), fill(r.Prompt, values)
	}
	if r.Kind == "qa" {
		return r.qaPrompts(i)
	}
	return fill(r.System, r.Inputs[i/r.perInput]), fill(r.Prompt, r.Inputs[i/r.perInput])
}

// fill is one pass: a value that itself contains {{x}} is not expanded again.
func fill(text string, values map[string]string) string {
	return placeholder.ReplaceAllStringFunc(text, func(match string) string {
		return values[placeholder.FindStringSubmatch(match)[1]]
	})
}

// SeedFor gives each record its own seed, so repetitions of one prompt differ.
func (r *Recipe) SeedFor(i int) int64 {
	return r.Seed + int64(i)
}
