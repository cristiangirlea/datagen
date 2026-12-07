package bridge

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"regexp"
)

// EmbedDimensions is the length of every vector protocol v1 gives.
const EmbedDimensions = 384

// RerankResult holds the score of each document, by the document's place in the request.
type RerankResult struct {
	Model  string
	Scores []float64
}

// EmbedResult holds one vector for each text, in the request's order.
type EmbedResult struct {
	Model   string
	Vectors [][]float64
}

// decode reads one JSON value and nothing after it. The errors say nothing of what was read.
func decode(result []byte, into any) bool {
	dec := json.NewDecoder(bytes.NewReader(result))
	if dec.Decode(into) != nil {
		return false
	}
	_, err := dec.Token()
	return err == io.EOF
}

// modelName is the names of models as they are: letters, digits and a few separators, so a text of any other kind cannot be taken for one.
var modelName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$`)

// ValidModel is a model name as a result may give it and a manifest may hold it.
func ValidModel(name string) bool {
	return len(name) <= maxModelBytes && modelName.MatchString(name)
}

// JSON is the result as this tool stores it: the fields that were checked, written by this tool, and nothing the bridge added.
func (v RerankResult) JSON() []byte {
	type ranking struct {
		Index int     `json:"index"`
		Score float64 `json:"score"`
	}
	rankings := make([]ranking, len(v.Scores))
	for i, score := range v.Scores {
		rankings[i] = ranking{i, score}
	}
	data, _ := json.Marshal(struct {
		Model    string    `json:"model"`
		Rankings []ranking `json:"rankings"`
	}{v.Model, rankings})
	return data
}

// JSON is the result as this tool stores it: the fields that were checked, written by this tool, and nothing the bridge added.
func (v EmbedResult) JSON() []byte {
	dimensions := 0
	if len(v.Vectors) > 0 {
		dimensions = len(v.Vectors[0])
	}
	data, _ := json.Marshal(struct {
		Model      string      `json:"model"`
		Dimensions int         `json:"dimensions"`
		Vectors    [][]float64 `json:"vectors"`
	}{v.Model, dimensions, v.Vectors})
	return data
}

func (r Request) malformed(what string) error {
	return fmt.Errorf("bridge %s: the result %s", r.Task, what)
}

// Rerank checks a result against the request it answers: exactly the documents sent, each index once, every score finite.
func (r Request) Rerank(result []byte) (RerankResult, error) {
	if r.Task != TaskRerank {
		return RerankResult{}, errors.New("not a rerank request")
	}
	var found struct {
		Model    *string `json:"model"`
		Rankings []struct {
			Index *int     `json:"index"`
			Score *float64 `json:"score"`
		} `json:"rankings"`
	}
	if !decode(result, &found) || found.Model == nil || found.Rankings == nil {
		return RerankResult{}, r.malformed("is not a rerank result")
	}
	if !ValidModel(*found.Model) {
		return RerankResult{}, r.malformed("names no usable model")
	}
	if len(found.Rankings) != r.n {
		return RerankResult{}, r.malformed("does not rank exactly the documents sent")
	}
	scores := make([]float64, r.n)
	seen := make([]bool, r.n)
	for _, ranked := range found.Rankings {
		if ranked.Index == nil || ranked.Score == nil || *ranked.Index < 0 || *ranked.Index >= r.n || seen[*ranked.Index] {
			return RerankResult{}, r.malformed("does not rank exactly the documents sent")
		}
		if math.IsNaN(*ranked.Score) || math.IsInf(*ranked.Score, 0) {
			return RerankResult{}, r.malformed("has a score that is not finite")
		}
		seen[*ranked.Index], scores[*ranked.Index] = true, *ranked.Score
	}
	return RerankResult{Model: *found.Model, Scores: scores}, nil
}

// Embed checks a result against the request it answers: one vector for each text, all of the length the result states, every component finite, and each vector of unit length, so that a dot product is a cosine.
func (r Request) Embed(result []byte) (EmbedResult, error) {
	if r.Task != TaskEmbed {
		return EmbedResult{}, errors.New("not an embed request")
	}
	var found struct {
		Model      *string      `json:"model"`
		Dimensions *int         `json:"dimensions"`
		Vectors    [][]*float64 `json:"vectors"`
	}
	if !decode(result, &found) || found.Model == nil || found.Dimensions == nil || found.Vectors == nil {
		return EmbedResult{}, r.malformed("is not an embed result")
	}
	if !ValidModel(*found.Model) {
		return EmbedResult{}, r.malformed("names no usable model")
	}
	if len(found.Vectors) != r.n {
		return EmbedResult{}, r.malformed("does not hold one vector for each text")
	}
	if *found.Dimensions != EmbedDimensions {
		return EmbedResult{}, r.malformed("is not of the dimensions protocol v1 gives")
	}
	vectors := make([][]float64, len(found.Vectors))
	for i, vector := range found.Vectors {
		if len(vector) != *found.Dimensions {
			return EmbedResult{}, r.malformed("has a vector that is not of the dimensions it states")
		}
		vectors[i] = make([]float64, len(vector))
		var squares float64
		for j, c := range vector {
			// A null is no number; a number beyond float64 fails to decode, so only the two specials are left to refuse.
			if c == nil || math.IsNaN(*c) || math.IsInf(*c, 0) {
				return EmbedResult{}, r.malformed("has a component that is not a finite number")
			}
			vectors[i][j] = *c
			squares += float64(*c * *c)
		}
		// Six decimals of rounding move the squared length by at most 1e-6 times the square root of the dimensions; twice that is allowed.
		if math.Abs(squares-1) > 2e-6*math.Sqrt(float64(len(vector))) {
			return EmbedResult{}, r.malformed("has a vector that is not of unit length")
		}
	}
	return EmbedResult{Model: *found.Model, Vectors: vectors}, nil
}
