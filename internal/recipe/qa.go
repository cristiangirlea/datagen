package recipe

import (
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/big"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/cristiangirlea/datagen/internal/corpus"
	"github.com/cristiangirlea/datagen/internal/qa"
	"github.com/cristiangirlea/datagen/internal/schema"
)

// Bounds of the qa members: a chosen value goes into every prompt and every record.
const (
	MaxCategories            = 16
	MaxCategoryValues        = 256
	MaxWeight                = 1_000_000
	MaxUnanswerableDocuments = 4
	maxValueBytes            = 256
	maxRubricBytes           = 16 << 10
	maxShareBytes            = 32
	// A reply that is cut off rejects its record, and the judge writes up to three sentences before its verdict.
	minJudgeTokens = 256
)

// documentPlaceholder is filled with the text of the sampled document, or documents.
const documentPlaceholder = "document"

var categoryName = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]{0,63}$`)

// A share is a plain decimal: without an exponent its exact value is its digits.
var sharePattern = regexp.MustCompile(`^-?[0-9]+(\.[0-9]+)?$`)

// Category is one dimension the set is diverse in on purpose; every record gets one of its values.
type Category struct {
	Name   string     `json:"name"`
	Values []Weighted `json:"values"`
}

// Weighted is a value and how often it is chosen, relative to the others of its category.
type Weighted struct {
	Value  string `json:"value"`
	Weight int    `json:"weight"`
}

// Unanswerable asks for records whose question none of their sampled documents answers.
type Unanswerable struct {
	// Share is the number as the recipe writes it: the nearest binary fraction of 0.29 is below it, and 50 records would give 14, not 15.
	Share     json.RawMessage `json:"share"`
	Documents *int            `json:"documents"`
}

// share is the exact value of the member.
func (u *Unanswerable) share() (*big.Rat, error) {
	text := string(u.Share)
	switch {
	case text == "" || text == "null":
		return nil, errors.New("unanswerable.share is missing")
	case len(text) > maxShareBytes || !sharePattern.MatchString(text):
		return nil, fmt.Errorf("unanswerable.share must be a plain decimal number such as 0.25, without an exponent, of at most %d characters", maxShareBytes)
	}
	// The pattern leaves nothing SetString refuses.
	share, _ := new(big.Rat).SetString(text)
	// By its value: -0 is zero.
	if share.Sign() < 0 || share.Cmp(big.NewRat(1, 1)) > 0 {
		return nil, errors.New("unanswerable.share must be from 0 to 1")
	}
	return share, nil
}

// Judge is the model of the second pass; the rubric is added to its instructions.
type Judge struct {
	Endpoint string   `json:"endpoint"`
	Model    Model    `json:"model"`
	Sampling Sampling `json:"sampling"`
	Rubric   string   `json:"rubric"`
}

// Bridge is the service that scores a qa dataset's records: the rerank score of each answer against its document and the similarity of each question to the earlier ones.
// Its token is never a member: it comes from the environment alone.
type Bridge struct {
	// Endpoint is the API base path, like the model's: jobs go to <endpoint>/jobs.
	Endpoint string `json:"endpoint"`
}

// JudgeOverride replaces values of the recipe's judge; an empty one keeps the recipe's.
type JudgeOverride struct {
	Endpoint   string
	ModelID    string
	FileSHA256 string
	Family     string
}

func (r *Recipe) validateQA(members map[string]any) error {
	for _, name := range []string{"inputs", "per_input"} {
		if _, set := members[name]; set {
			return fmt.Errorf("%s is a member of record recipes only", name)
		}
	}
	if _, set := members["schema"]; set {
		return errors.New("schema is not a member of a qa recipe: the tool owns the schema of the replies")
	}
	// Required here and not only by the judge: adding it later would change the recipe's hash, and the dataset could not be judged.
	if r.Model.Family == "" {
		return errors.New("model.family is missing: a qa dataset is judged by a model of another family")
	}
	if err := corpus.CheckPath(r.Corpus); err != nil {
		return err
	}
	switch {
	case r.Count == nil:
		return errors.New("count is missing")
	case *r.Count < 0:
		return errors.New("count must not be negative")
	case *r.Count > MaxRecords:
		return fmt.Errorf("more than %d records in one recipe", MaxRecords)
	}
	if err := r.validSeed(); err != nil {
		return err
	}
	if err := r.validCategories(); err != nil {
		return err
	}
	var share *big.Rat
	if u := r.Unanswerable; u != nil {
		var err error
		if share, err = u.share(); err != nil {
			return err
		}
		switch {
		case u.Documents == nil:
			return errors.New("unanswerable.documents is missing")
		case *u.Documents < 1 || *u.Documents > MaxUnanswerableDocuments:
			return fmt.Errorf("unanswerable.documents must be from 1 to %d", MaxUnanswerableDocuments)
		case r.UnanswerablePrompt == "":
			return errors.New("unanswerable_prompt is missing")
		}
	} else if r.UnanswerablePrompt != "" {
		return errors.New("unanswerable_prompt needs the unanswerable member")
	}
	if r.Prompt == "" {
		return errors.New("prompt is missing")
	}
	if err := r.validTemplates(); err != nil {
		return err
	}
	if r.Judge != nil {
		if err := r.Judge.validate(); err != nil {
			return err
		}
	}
	if r.Bridge != nil {
		endpoint, err := cleanEndpoint(r.Bridge.Endpoint)
		if err != nil {
			// Every message of cleanEndpoint starts with the member's name.
			return fmt.Errorf("bridge.%w", err)
		}
		r.Bridge.Endpoint = endpoint
	}
	if _, set := members["turns"]; !set {
		r.Turns = 1
	}
	if r.Turns < 1 || r.Turns > qa.MaxTurns {
		return fmt.Errorf("turns must be from 1 to %d", qa.MaxTurns)
	}
	if r.Turns > 1 {
		r.answerableSchema = qa.Conversation(r.Turns, true)
		r.unanswerableSchema = qa.Conversation(r.Turns, false)
	}
	r.unanswerable = r.plan(share)
	return nil
}

func (r *Recipe) validCategories() error {
	if len(r.Categories) > MaxCategories {
		return fmt.Errorf("more than %d categories", MaxCategories)
	}
	names := map[string]bool{}
	for i, c := range r.Categories {
		switch {
		case !categoryName.MatchString(c.Name):
			return fmt.Errorf("categories[%d].name must be a placeholder name: a letter or '_', then letters, digits or '_', 64 at most", i)
		case c.Name == documentPlaceholder:
			return fmt.Errorf("categories[%d].name is the placeholder of the document", i)
		case names[c.Name]:
			return fmt.Errorf("category %s is there twice", c.Name)
		case len(c.Values) == 0:
			return fmt.Errorf("category %s has no values", c.Name)
		case len(c.Values) > MaxCategoryValues:
			return fmt.Errorf("category %s has more than %d values", c.Name, MaxCategoryValues)
		}
		names[c.Name] = true
		values := map[string]bool{}
		for j, v := range c.Values {
			switch {
			case v.Value == "" || len(v.Value) > maxValueBytes:
				return fmt.Errorf("category %s: value %d must be 1 to %d bytes", c.Name, j, maxValueBytes)
			case values[v.Value]:
				return fmt.Errorf("category %s: value %d is there twice", c.Name, j)
			case v.Weight < 1 || v.Weight > MaxWeight:
				return fmt.Errorf("category %s: the weight of value %d must be an integer from 1 to %d", c.Name, j, MaxWeight)
			}
			values[v.Value] = true
		}
	}
	return nil
}

// validTemplates refuses a placeholder nothing fills, and a prompt that would not show the model its document.
func (r *Recipe) validTemplates() error {
	for _, template := range []struct {
		name          string
		text          string
		needsDocument bool
	}{
		{"system", r.System, false},
		{"prompt", r.Prompt, true},
		{"unanswerable_prompt", r.UnanswerablePrompt, r.Unanswerable != nil},
	} {
		hasDocument := false
		for _, match := range placeholder.FindAllStringSubmatch(template.text, -1) {
			if match[1] == documentPlaceholder {
				hasDocument = true
			} else if !slices.ContainsFunc(r.Categories, func(c Category) bool { return c.Name == match[1] }) {
				return fmt.Errorf("%s has {{%s}}, which is neither {{%s}} nor a category", template.name, match[1], documentPlaceholder)
			}
		}
		if template.needsDocument && !hasDocument {
			return fmt.Errorf("%s lacks the {{%s}} placeholder", template.name, documentPlaceholder)
		}
	}
	return nil
}

func (j *Judge) validate() error {
	endpoint, err := cleanEndpoint(j.Endpoint)
	if err != nil {
		// Every message of cleanEndpoint starts with the member's name.
		return fmt.Errorf("judge.%w", err)
	}
	j.Endpoint = endpoint
	if err := j.Model.validate("judge.model"); err != nil {
		return err
	}
	if j.Model.Family == "" {
		return errors.New("judge.model.family is missing")
	}
	if err := j.Sampling.validate("judge.sampling"); err != nil {
		return err
	}
	if j.Sampling.MaxTokens < minJudgeTokens {
		return fmt.Errorf("judge.sampling.max_tokens must be at least %d: the judge writes its reason before its verdict", minJudgeTokens)
	}
	if len(j.Rubric) > maxRubricBytes {
		return fmt.Errorf("judge.rubric must be at most %d bytes", maxRubricBytes)
	}
	return nil
}

// JudgeWith is the recipe's judge with the overrides applied. It is refused unless it is another model, of another family, than the generator: a model grading its own output shares its blind spots.
func (r *Recipe) JudgeWith(o JudgeOverride) (*Judge, error) {
	if r.Kind != "qa" {
		return nil, fmt.Errorf("the judge pass is for qa recipes, this one is of kind %s", r.Kind)
	}
	if r.Judge == nil {
		return nil, errors.New("the recipe has no judge member")
	}
	j := *r.Judge
	for _, value := range []struct{ to, from *string }{
		{&j.Endpoint, &o.Endpoint}, {&j.Model.ID, &o.ModelID}, {&j.Model.FileSHA256, &o.FileSHA256}, {&j.Model.Family, &o.Family},
	} {
		// The judged manifest names the judge: a value it cannot hold as given would name another model.
		if !utf8.ValidString(*value.from) {
			return nil, errors.New("a judge override is not valid UTF-8")
		}
		if *value.from != "" {
			*value.to = *value.from
		}
	}
	if err := j.validate(); err != nil {
		return nil, err
	}
	switch {
	case strings.EqualFold(j.Model.Family, r.Model.Family):
		return nil, fmt.Errorf("the judge is of the generator's family %q; it must be of another one", r.Model.Family)
	case strings.EqualFold(j.Model.ID, r.Model.ID):
		return nil, fmt.Errorf("the judge has the generator's model id %q; it must be another model", r.Model.ID)
	case j.Model.FileSHA256 == r.Model.FileSHA256:
		return nil, errors.New("the judge has the generator's model file hash; it must be another model")
	}
	return &j, nil
}

// SetCorpus gives a qa recipe its documents, refused when it samples more of them than there are.
func (r *Recipe) SetCorpus(c *corpus.Corpus) error {
	if r.Kind != "qa" {
		return fmt.Errorf("a recipe of kind %s has no corpus", r.Kind)
	}
	n := len(c.Documents)
	if n == 0 && r.Records() > 0 {
		return errors.New("has no documents")
	}
	if slices.Contains(r.unanswerable, true) && *r.Unanswerable.Documents > n {
		return fmt.Errorf("has %d documents, fewer than the %d an unanswerable record samples", n, *r.Unanswerable.Documents)
	}
	r.corpus = c
	return nil
}

// Documents is the corpus of a qa recipe.
func (r *Recipe) Documents() *corpus.Corpus {
	return r.corpus
}

// ReplySchema is supplied by a record recipe or fixed by the tool for qa and task replies.
func (r *Recipe) ReplySchema(i int) (json.RawMessage, *schema.Schema) {
	switch {
	case r.Kind != "qa":
		return r.Schema, r.compiled
	case r.Turns > 1:
		s := r.answerableSchema
		if r.unanswerable[i] {
			s = r.unanswerableSchema
		}
		return s.Raw, s.Compiled
	case r.unanswerable[i]:
		return json.RawMessage(qa.UnanswerableSchema), qa.Unanswerable
	}
	return json.RawMessage(qa.AnswerableSchema), qa.Answerable
}

// bits is 64 bits that depend on the seed, the record and the purpose alone. SHA-256 and not math/rand: no Go release changes what a recipe samples.
func (r *Recipe) bits(i int, purpose string, attempt int) uint64 {
	sum := sha256.Sum256(fmt.Appendf(nil, "datagen sample v1\n%d\n%d\n%d:%s\n%d\n", r.Seed, i, len(purpose), purpose, attempt))
	return binary.BigEndian.Uint64(sum[:8])
}

// below is a uniform number from 0 to n-1.
func (r *Recipe) below(i int, purpose string, n int) int {
	// 2^64 is not a multiple of every n: a value in the incomplete last block is drawn again, so no number is favoured.
	rest := (math.MaxUint64%uint64(n) + 1) % uint64(n)
	for attempt := 0; ; attempt++ {
		if v := r.bits(i, purpose, attempt); v <= math.MaxUint64-rest {
			return int(v % uint64(n))
		}
	}
}

// plan decides which records are unanswerable: an exact number of them, at indices the seed picks. A nil share means none.
func (r *Recipe) plan(share *big.Rat) []bool {
	n := *r.Count
	flags := make([]bool, n)
	if share == nil {
		return flags
	}
	// Rounded once, a half up, in exact arithmetic: the share is of the whole set, not a chance per record.
	scaled := new(big.Rat).Mul(share, big.NewRat(int64(n), 1))
	scaled.Add(scaled, big.NewRat(1, 2))
	want := int(new(big.Int).Quo(scaled.Num(), scaled.Denom()).Int64())
	order, scores := make([]int, n), make([]uint64, n)
	for i := range n {
		order[i], scores[i] = i, r.bits(i, "unanswerable", 0)
	}
	// The records with the lowest scores; the index settles a tie, so the order is total.
	slices.SortFunc(order, func(a, b int) int {
		return cmp.Or(cmp.Compare(scores[a], scores[b]), cmp.Compare(a, b))
	})
	for _, i := range order[:want] {
		flags[i] = true
	}
	return flags
}

// Sample is what record i of a qa recipe is written from.
type Sample struct {
	Answerable bool
	HasHistory bool
	// One document for an answerable record; for an unanswerable one, as many different ones as the recipe says.
	Documents []corpus.Document
	// In the recipe's order.
	Categories []qa.Choice
}

// Sample draws the documents and one value of every category for record i.
func (r *Recipe) Sample(i int) Sample {
	s := Sample{Answerable: !r.unanswerable[i], HasHistory: r.Turns > 1}
	want := 1
	if !s.Answerable {
		want = *r.Unanswerable.Documents
	}
	// taken stays sorted, so a draw among the documents that are left can be counted past the ones taken.
	var taken []int
	for n := range want {
		at := r.below(i, "document "+strconv.Itoa(n), len(r.corpus.Documents)-n)
		position := 0
		for ; position < len(taken) && at >= taken[position]; position++ {
			at++
		}
		taken = slices.Insert(taken, position, at)
		s.Documents = append(s.Documents, r.corpus.Documents[at])
	}
	for _, c := range r.Categories {
		total := 0
		for _, v := range c.Values {
			total += v.Weight
		}
		// The category's name is in the draw: adding a category changes no other choice.
		at := r.below(i, "category "+c.Name, total)
		for _, v := range c.Values {
			if at < v.Weight {
				s.Categories = append(s.Categories, qa.Choice{Name: c.Name, Value: v.Value})
				break
			}
			at -= v.Weight
		}
	}
	return s
}

func (r *Recipe) qaPrompts(i int) (system, user string) {
	s := r.Sample(i)
	values := map[string]string{documentPlaceholder: documentText(s.Documents)}
	for _, choice := range s.Categories {
		values[choice.Name] = choice.Value
	}
	prompt := r.Prompt
	if !s.Answerable {
		prompt = r.UnanswerablePrompt
	}
	system, user = fill(r.System, values), fill(prompt, values)
	if s.HasHistory {
		user += fmt.Sprintf("\n\nWrite one conversation on a single topic. Put exactly %d earlier exchanges in history, in order. Use only the first document for every history exchange. Each has a different question, a brief answer and an exact quote copied from that document with the original capitalization. The task above describes the final question. Ask a new follow-up that needs the previous answer to make sense. Refer back with a pronoun or short phrase instead of restating the subject.", r.Turns-1)
		if !s.Answerable {
			if len(s.Documents) > 1 {
				user += " Only Document 1 supplies history quotes. The other documents are only for checking that the final question cannot be answered."
			}
			user += " Neither the history nor any supplied document may answer that final question. Omit its answer and quote."
		} else {
			user += " Support the final answer with an exact quote from the document as well."
		}
	}
	return system, user
}

// documentText is what {{document}} becomes: the text itself, or several texts under numbered headings.
func documentText(documents []corpus.Document) string {
	if len(documents) == 1 {
		return documents[0].Text
	}
	var b strings.Builder
	for n, d := range documents {
		if n > 0 {
			b.WriteString("\n\n")
		}
		fmt.Fprintf(&b, "Document %d:\n%s", n+1, d.Text)
	}
	return b.String()
}
