package runner

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/cristiangirlea/datagen/internal/qa"
	"github.com/cristiangirlea/datagen/internal/recipe"
)

// Give every conversation the same final question. Only the history distinguishes them.
func conversations(s *qaSpace) {
	s.edit(`"count": 12`, `"count": 12,"turns":3`)
	r := s.load()
	s.sc.setGenerate(func(i int, a asked) (string, string) {
		sample := r.Sample(i)
		doc := sample.Documents[0]
		quote := quoteOf(doc.Text)
		prior := []qa.Turn{
			{Question: questionOf(i), Answer: "Earlier " + answerOf(i), Quote: strings.Replace(quote, " ", "  ", 1)},
			{Question: "And then?", Answer: "A second answer.", Quote: marker},
		}
		m := map[string]any{"history": prior, "question": "How often?"}
		if sample.Answerable {
			m["answer"] = answerOf(i)
			m["quote"] = quote
		}
		b, _ := json.Marshal(m)
		return string(b), "stop"
	})
}

func TestConversationsThroughBridgeAndJudge(t *testing.T) {
	s := newBridgeSpace(t)
	conversations(s.qaSpace)
	r := s.load()
	yes, no := s.kinds()
	if got := s.mustRunBridge(4); got.Accepted != 12 || got.Calls != 12 {
		t.Fatal(got)
	}
	initial := s.dataset()
	lines := strings.Split(strings.TrimSpace(initial[0]), "\n")
	for i, line := range lines {
		idx, reply, err := qa.ParseLine([]byte(line))
		sample := r.Sample(i)
		if err != nil || idx != i || len(reply.History) != 2 ||
			reply.History[0].Quote != quoteOf(sample.Documents[0].Text) || reply.History[1].Quote != marker ||
			reply.Question != "How often?" || (reply.Answer != "") != sample.Answerable || (reply.Quote != "") != sample.Answerable {
			t.Fatalf("line %d: %s", i, line)
		}
	}
	embedded, ranked := 0, 0
	for _, job := range s.b.posted() {
		var in struct {
			Texts []string
			Query string
		}
		if err := json.Unmarshal(job.Input, &in); err != nil {
			t.Fatal(err)
		}
		if job.Task == "embed" {
			for _, text := range in.Texts {
				want, _ := json.Marshal([]string{questionOf(embedded), "Earlier " + answerOf(embedded), "And then?", "A second answer.", "How often?"})
				if text != string(want) {
					t.Fatalf("embedding %q, want %s", text, want)
				}
				embedded++
			}
		} else if job.Task == "rerank" {
			if in.Query != answerOf(number(in.Query)) || !r.Sample(number(in.Query)).Answerable {
				t.Errorf("rerank %q", in.Query)
			}
			ranked++
		}
	}
	if embedded != 12 || ranked != 6 {
		t.Fatalf("%d embeddings, %d reranks", embedded, ranked)
	}
	if got := s.mustRunBridge(1); got.CacheHits != 12 || got.BridgeCalls != 0 || initial != s.dataset() {
		t.Fatalf("replay %+v", got)
	}
	s.sc.setJudge(func(i int, _ string, a asked) (string, string) {
		var input struct {
			History                    []qa.Turn
			Document, Question, Answer string
			Source                     string `json:"history_document"`
		}
		sample := r.Sample(i)
		if err := json.Unmarshal([]byte(a.User), &input); err != nil || len(input.History) != 2 || input.History[0].Question != questionOf(i) || input.Question != "How often?" {
			t.Errorf("missing context: %d", i)
		}
		if sample.Answerable {
			if input.Answer != answerOf(i) || a.Schema != qa.SupportedSchema || input.Document != sample.Documents[0].Text {
				t.Errorf("judge input for %d", i)
			}
			return fmt.Sprintf(`{"reason":"r","supported":%t}`, i != yes[0]), "stop"
		}
		if input.Source != sample.Documents[0].Text || input.Answer != "" || a.Schema != qa.ContextVerdictSchema {
			t.Errorf("judge input for %d", i)
		}
		if i == no[2] {
			return `{"reason":"r","answers":false}`, "stop"
		}
		return fmt.Sprintf(`{"reason":"r","supported":%t,"answers":%t}`, i != no[0], i == no[1] && input.Document == sample.Documents[1].Text), "stop"
	})
	if got := s.mustJudge(); got.Accepted != 8 || got.Rejected != 4 || got.Calls != 18 {
		t.Fatal(got)
	}
	if got := s.mustJudge(); got.CacheHits != 18 || got.Calls != 0 {
		t.Fatal(got)
	}
	reasons := files(t, s.judged)[1]
	if strings.Count(reasons, "did not confirm both conversational coherence and support") != 2 ||
		!strings.Contains(reasons, "finds an answer in the history or document") {
		t.Fatal(reasons)
	}
	var labels strings.Builder
	for i := range lines {
		fmt.Fprintf(&labels, "{\"index\":%d,\"grounded\":%t,\"duplicate_of\":null}\n", i, i != no[1] && i != yes[0])
	}
	c, err := Calibrate(CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: writeLabels(t, labels.String()), Judged: s.judged})
	if err != nil {
		t.Fatal(err)
	}
	if c.Labels != 12 || c.Answerable != 6 || c.NotGrounded != 2 || c.Judge == nil || *c.Judge != (Confusion{Rejected: 4, Right: 2, Wrong: 2}) {
		t.Fatalf("calibration %+v, judge %+v", c, c.Judge)
	}
}

func TestConversationRejectsAndCounts(t *testing.T) {
	s := newQASpace(t)
	conversations(s)
	yes, no := s.kinds()
	generate := s.sc.generate
	s.sc.setGenerate(func(i int, a asked) (string, string) {
		raw, finish := generate(i, a)
		switch i {
		case no[0], yes[0]:
			raw = strings.Replace(raw, `"quote":"`, `"quote":"invented `, 1)
		case no[1], yes[1]:
			raw = strings.Replace(raw, `"history":[`, `"history":[{},`, 1)
		case yes[2]:
			raw = strings.NewReplacer(questionOf(i), questionOf(no[2]), answerOf(i), answerOf(no[2])).Replace(raw)
		case yes[3]:
			raw = strings.Replace(raw, "How often?", "And then?", 1)
		case no[3]:
			raw = strings.Replace(raw, questionOf(i), "And then?", 1)
		case yes[4]:
			raw = strings.Replace(raw, `"history":[`, `"missing":[`, 1)
		}
		return raw, finish
	})
	if got := s.mustRun(4); got.Accepted != 4 || got.Rejected != 8 {
		t.Fatal(got)
	}
	rejects := s.file("rejects.jsonl")
	for kind, want := range map[string]int{"grounded": 2, "schema": 3, "duplicate": 3} {
		if strings.Count(rejects, `"filter":"`+kind+`"`) != want {
			t.Fatalf("%s rejects: %s", kind, rejects)
		}
	}
	s.sc.setJudge(func(i int, _ string, a asked) (string, string) {
		if a.Schema == qa.ContextVerdictSchema {
			return `{"reason":"r","supported":true,"answers":false}`, "stop"
		}
		return `{"reason":"r","supported":true}`, "stop"
	})
	if got := s.mustJudge(); got.Accepted != 4 {
		t.Fatal(got)
	}
}

func TestJudgeRefusesChangedHistoryBeforeCalls(t *testing.T) {
	for _, edit := range []struct{ old, new string }{
		{`"history":[`, `"other":[`}, {`"history":[`, `"history":[{"question":"Q","answer":"A","quote":"Z"},`},
		{`"quote":"`, `"quote":"absent `}, {`"answer":"Earlier ANSWER-TEXT 0."`, `"answer":""`},
		{`"quote":"The `, `"quote":"The  `},
		{`"question":"How often?"`, `"question":"And then?"`},
	} {
		s := newQASpace(t)
		conversations(s)
		s.mustRun(4)
		s.rewrite("data.jsonl", func(text string) string { return strings.Replace(text, edit.old, edit.new, 1) })
		if _, err := s.judge(recipe.JudgeOverride{}); err == nil || s.f.judged() != 0 {
			t.Fatalf("accepted %q or contacted judge", edit.new)
		}
	}
}

func TestBlankFollowUpStopsBridgeBeforeJobs(t *testing.T) {
	s := newBridgeSpace(t)
	conversations(s.qaSpace)
	generate := s.sc.generate
	s.sc.setGenerate(func(i int, a asked) (string, string) {
		raw, finish := generate(i, a)
		if i == 5 {
			raw = strings.Replace(raw, "How often?", ` \t `, 1)
		}
		return raw, finish
	})
	_, err := s.runBridge(4)
	if err == nil || err.Error() != "record 5: embed: the question has no character but whitespace" || s.b.requests != 0 {
		t.Fatalf("error %v, bridge requests %d", err, s.b.requests)
	}
}

func TestBothPassesRefuseInvalidHistory(t *testing.T) {
	for _, kind := range []string{"single", "oversized", "embedding"} {
		t.Run(kind, func(t *testing.T) {
			s := newBridgeSpace(t)
			if kind != "single" {
				conversations(s.qaSpace)
			}
			s.mustRunBridge(4)
			labels := writeLabelsFor(t, s.out)
			s.rewrite("data.jsonl", func(text string) string {
				excess := strings.Repeat(`{},`, 10000)
				switch kind {
				case "single":
					return strings.Replace(text, "{", `{"history":[`+excess+`{}],`, 1)
				case "embedding":
					return strings.Replace(text, "A second answer.", strings.Repeat("x", 8190), 1)
				default:
					return strings.Replace(text, `"history":[`, `"history":[`+excess, 1)
				}
			})
			if _, err := s.judge(recipe.JudgeOverride{}); err == nil || s.f.judged() != 0 {
				t.Fatal("accepted invalid history or contacted judge")
			}
			if _, err := Calibrate(CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: labels}); err == nil {
				t.Fatal("calibrated invalid history")
			}
		})
	}
}

func TestOneConversationSkipsEmbeddingLimit(t *testing.T) {
	s := newBridgeSpace(t)
	conversations(s.qaSpace)
	_, no := s.kinds()
	generate := s.sc.generate
	s.sc.setGenerate(func(i int, a asked) (string, string) {
		if i != no[0] {
			return "{}", "stop"
		}
		raw, finish := generate(i, a)
		return strings.Replace(raw, "A second answer.", strings.Repeat("x", 8190), 1), finish
	})
	if got := s.mustRunBridge(4); got.Accepted != 1 || s.b.requests != 0 {
		t.Fatal(got)
	}
	s.sc.setJudge(func(int, string, asked) (string, string) {
		return `{"reason":"r","supported":true,"answers":false}`, "stop"
	})
	if got := s.mustJudge(); got.Accepted != 1 {
		t.Fatal(got)
	}
	c, err := Calibrate(CalibrateOptions{Recipe: s.recipe, In: s.out, Labels: writeLabelsFor(t, s.out), Judged: s.judged})
	if err != nil || c.Labels != 1 || c.Dedup.Unscored != 1 {
		t.Fatalf("calibration %+v, error %v", c, err)
	}
}

func TestHistoryNeedsFirstSourceAndStrictMembers(t *testing.T) {
	s := newQASpace(t)
	conversations(s)
	r := s.load()
	_, no := s.kinds()
	generate := s.sc.generate
	s.sc.setGenerate(func(i int, a asked) (string, string) {
		raw, finish := generate(i, a)
		switch i {
		case no[0]:
			raw = strings.Replace(raw, `"quote":"`+marker+`"`, `"quote":"`+quoteOf(r.Sample(i).Documents[1].Text)+`"`, 1)
		case no[1]:
			raw = strings.Replace(raw, `"answer":"A second answer.",`, "", 1)
		case no[2]:
			raw = strings.Replace(raw, `"history":[{`, `"history":[{"private_extra":1,`, 1)
		case no[3]:
			raw = strings.Replace(raw, `"history":[{`, `"history":[{"answer":"private_extra",`, 1)
		}
		return raw, finish
	})
	if got := s.mustRun(4); got.Rejected != 4 {
		t.Fatal(got)
	}
	for _, line := range strings.Split(strings.TrimSpace(s.file("rejects.jsonl")), "\n") {
		var rej struct {
			Index          int
			Filter, Reason string
		}
		if err := json.Unmarshal([]byte(line), &rej); err != nil || strings.Contains(rej.Reason, "private_extra") ||
			(rej.Index == no[0] && rej.Filter != "grounded") || (rej.Index != no[0] && rej.Filter != "schema") {
			t.Fatal(line)
		}
	}
}
