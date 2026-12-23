package runner

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"runtime"

	"github.com/cristiangirlea/datagen/internal/bridge"
	"github.com/cristiangirlea/datagen/internal/cache"
	"github.com/cristiangirlea/datagen/internal/dataset"
	"github.com/cristiangirlea/datagen/internal/filter"
	"github.com/cristiangirlea/datagen/internal/qa"
	"github.com/cristiangirlea/datagen/internal/recipe"
)

// A stored bridge result has no finish reason of a model; the cache needs one.
const storedResult = "result"

// bridgeWorkers bounds the jobs in flight at the bridge, whatever --parallel is: that is for the model's slots.
const bridgeWorkers = 4

// signalStage computes the bridge's numbers for the accepted records of a qa run: the rerank score of each answer against its document, and the highest similarity of each question to an earlier accepted one.
// Nothing is rejected on them.
type signalStage struct {
	rec    *recipe.Recipe
	client *bridge.Client
	store  *cache.Cache
	keys   []string
	// sums are the digests of the replies the filters judged, by record index: no later read may see another reply.
	sums     [][sha256.Size]byte
	parallel int
	count    *tally
}

// reply is the generator's reply to record i, read back from the cache.
func (st *signalStage) reply(i int) (qa.Reply, error) {
	entry, ok, err := st.store.Get(st.keys[i])
	if err != nil {
		return qa.Reply{}, fmt.Errorf("record %d: cache: %w", i, err)
	}
	if !ok {
		return qa.Reply{}, fmt.Errorf("record %d: its reply is no longer in the cache", i)
	}
	// The reply the filters saw, or none: the digest is checked before the reply is used.
	if digest(entry) != st.sums[i] {
		return qa.Reply{}, fmt.Errorf("record %d: its reply in the cache changed during the run", i)
	}
	reply, err := qa.ParseReply(entry.Content)
	if err != nil {
		return qa.Reply{}, fmt.Errorf("record %d: %w", i, err)
	}
	return reply, nil
}

// rerankRequest is the job for an answerable record: the answer is the query and the document its one candidate.
func (st *signalStage) rerankRequest(i int, reply qa.Reply) (bridge.Request, error) {
	document := st.rec.Sample(i).Documents[0]
	if err := bridge.CheckText(reply.Answer, true); err != nil {
		return bridge.Request{}, fmt.Errorf("record %d: rerank: the answer %w", i, err)
	}
	if err := bridge.CheckText(document.Text, true); err != nil {
		return bridge.Request{}, fmt.Errorf("record %d: rerank: document %q %w", i, document.ID, err)
	}
	return bridge.NewRerank(reply.Answer, []string{document.Text})
}

// batch is a run of accepted records, by position, whose questions go to the bridge in one job.
type batch struct{ from, to int }

// result is the bridge's answer to the request: from the cache when it is there, else from a job. check validates a result and gives back what is stored of it: the checked fields, written by this tool.
// A result that does not pass is an error naming the task and is never stored; one in the cache that does not pass is an error too, not a reason to ask again.
func (st *signalStage) result(ctx context.Context, r bridge.Request, check func(result []byte) ([]byte, error)) error {
	// The endpoint, the task and the exact input: never the token.
	key := cache.Key(st.rec.Bridge.Endpoint, "bridge "+r.Task, r.Input)
	entry, ok, err := st.store.Get(key)
	if err != nil {
		return fmt.Errorf("bridge %s: cache: %w", r.Task, err)
	}
	if ok {
		if _, err := check([]byte(entry.Content)); err != nil {
			return fmt.Errorf("%w (the result came from the cache)", err)
		}
		st.count.hits.Add(1)
		return nil
	}
	raw, err := st.client.Do(ctx, r)
	if err != nil {
		return err
	}
	checked, err := check(raw)
	if err != nil {
		return err
	}
	// The file as it will be written, after the escaping of the cache's own format: the token can be spelled by those bytes and by none before them.
	encoded, err := cache.Encode(key, cache.Entry{Content: string(checked), FinishReason: storedResult})
	if err != nil {
		return fmt.Errorf("bridge %s: cache: %w", r.Task, err)
	}
	if st.client.Holds(encoded) {
		return fmt.Errorf("bridge %s: the cache entry about to be written holds a text it must not", r.Task)
	}
	// Stored even when the run is being cancelled: the job is done. The cache keeps the first result stored for the key, which is the one used.
	stored, err := st.store.Put(key, cache.Entry{Content: string(checked), FinishReason: storedResult})
	if err != nil {
		return fmt.Errorf("bridge %s: cache: %w", r.Task, err)
	}
	st.count.calls.Add(1)
	if stored.Content != string(checked) {
		_, err := check([]byte(stored.Content))
		return err
	}
	return nil
}

// Check the messages before serialization can hide blank text, and enforce
// the length limit on the complete input sent to the bridge.
func embeddingQuery(reply qa.Reply) (string, error) {
	for _, turn := range reply.History {
		if err := bridge.CheckText(turn.Question, true); err != nil {
			return "", err
		}
		if err := bridge.CheckText(turn.Answer, true); err != nil {
			return "", err
		}
	}
	if len(reply.History) > 0 {
		if err := bridge.CheckText(reply.Question, true); err != nil {
			return "", err
		}
	}
	query := reply.Query()
	return query, bridge.CheckText(query, true)
}

// compute returns the signals by record index, and the bridge as the manifest names it. accepted is the accepted records' indices, in order.
func (st *signalStage) compute(ctx context.Context, accepted []int) ([]qa.Signals, dataset.BridgeInfo, error) {
	info := dataset.BridgeInfo{Endpoint: st.rec.Bridge.Endpoint}
	// Every input is checked against the bridge's limits before the first job: a refusal names a limit and an index or an id, never a text.
	var answerable []int
	var batches []batch
	var packer bridge.Packer
	start := 0
	for p, i := range accepted {
		if ctx.Err() != nil {
			return nil, info, errInterruptedWrite
		}
		reply, err := st.reply(i)
		if err != nil {
			return nil, info, err
		}
		if st.rec.Sample(i).Answerable {
			if _, err := st.rerankRequest(i, reply); err != nil {
				return nil, info, err
			}
			answerable = append(answerable, p)
		}
		// With one accepted record there is no earlier question to compare with.
		if len(accepted) < 2 {
			continue
		}
		query, err := embeddingQuery(reply)
		if err != nil {
			return nil, info, fmt.Errorf("record %d: embed: the question %w", i, err)
		}
		if !packer.Add(query) {
			batches = append(batches, batch{start, p})
			start = p
			packer.Reset()
			packer.Add(query)
		}
	}
	if len(accepted) >= 2 {
		batches = append(batches, batch{start, len(accepted)})
	}
	if err := ctx.Err(); err != nil {
		return nil, info, errInterruptedWrite
	}
	// Each worker writes only the slots of its own job; the slots are read after every worker ended.
	scores, rerankModels := make([]float64, len(answerable)), make([]string, len(answerable))
	vectors, embedModels := make([][]float64, len(accepted)), make([]string, len(batches))
	err := each(ctx, len(answerable)+len(batches), min(st.parallel, bridgeWorkers), func(ctx context.Context, n int) error {
		if n < len(answerable) {
			i := accepted[answerable[n]]
			reply, err := st.reply(i)
			if err != nil {
				return err
			}
			request, err := st.rerankRequest(i, reply)
			if err != nil {
				return err
			}
			var ranked bridge.RerankResult
			err = st.result(ctx, request, func(result []byte) ([]byte, error) {
				var err error
				if ranked, err = st.client.Rerank(request, result); err != nil {
					return nil, err
				}
				return ranked.JSON(), nil
			})
			if err != nil {
				return fmt.Errorf("record %d: %w", i, err)
			}
			scores[n], rerankModels[n] = ranked.Scores[0], ranked.Model
			return nil
		}
		b := batches[n-len(answerable)]
		texts := make([]string, 0, b.to-b.from)
		for _, i := range accepted[b.from:b.to] {
			reply, err := st.reply(i)
			if err != nil {
				return err
			}
			texts = append(texts, reply.Query())
		}
		request, err := bridge.NewEmbed(texts)
		if err != nil {
			return fmt.Errorf("records %d to %d: embed: %w", accepted[b.from], accepted[b.to-1], err)
		}
		var embedded bridge.EmbedResult
		err = st.result(ctx, request, func(result []byte) ([]byte, error) {
			var err error
			if embedded, err = st.client.Embed(request, result); err != nil {
				return nil, err
			}
			return embedded.JSON(), nil
		})
		if err != nil {
			return err
		}
		copy(vectors[b.from:b.to], embedded.Vectors)
		embedModels[n-len(answerable)] = embedded.Model
		return nil
	})
	if err != nil {
		return nil, info, err
	}
	// One model for the whole dataset, cached results and fresh ones alike: numbers of two models do not compare.
	if info.RerankModel, err = sameModel(bridge.TaskRerank, rerankModels); err != nil {
		return nil, info, err
	}
	if info.EmbedModel, err = sameModel(bridge.TaskEmbed, embedModels); err != nil {
		return nil, info, err
	}
	signals := make([]qa.Signals, len(st.keys))
	for n, p := range answerable {
		signals[accepted[p]].Rerank = &scores[n]
	}
	nearest, err := nearestQuestions(ctx, vectors)
	if err != nil {
		return nil, info, err
	}
	for p, near := range nearest {
		if near != nil {
			signals[accepted[p]].Nearest = &qa.Nearest{Index: accepted[near.position], Similarity: near.similarity}
		}
	}
	return signals, info, nil
}

// sameModel is the one model name of a task's results, "" when there were none.
func sameModel(task string, models []string) (string, error) {
	for _, m := range models {
		if m != models[0] {
			return "", fmt.Errorf("bridge %s: the bridge's model changed between results; run again with a new cache directory, against a bridge that serves one model", task)
		}
	}
	if len(models) == 0 {
		return "", nil
	}
	return models[0], nil
}

type neighbour struct {
	position   int
	similarity float64
}

// nearestQuestions gives each vector but the first its highest similarity to an earlier vector, and which one. The earliest wins a tie.
// Every vector is looked at by itself, so the answer does not depend on how many workers there are.
func nearestQuestions(ctx context.Context, vectors [][]float64) ([]*neighbour, error) {
	nearest := make([]*neighbour, len(vectors))
	if len(vectors) < 2 {
		return nearest, nil
	}
	size := len(vectors[0])
	for _, v := range vectors {
		if len(v) != size {
			return nil, errors.New("bridge embed: the vectors of two results are of different sizes")
		}
	}
	err := each(ctx, len(vectors)-1, runtime.GOMAXPROCS(0), func(_ context.Context, n int) error {
		p := n + 1
		best := neighbour{position: -1}
		for q := range p {
			if s := dot(vectors[p], vectors[q]); best.position < 0 || s > best.similarity {
				best = neighbour{q, s}
			}
		}
		if math.IsNaN(best.similarity) || math.IsInf(best.similarity, 0) {
			return errors.New("bridge embed: the vectors give a similarity that is not a finite number")
		}
		nearest[p] = &best
		return nil
	})
	return nearest, err
}

// dot is summed in the vectors' order, and every product is rounded on its own: a machine that fuses a multiplication into the sum would give other last digits, and with them other bytes.
func dot(a, b []float64) float64 {
	var sum float64
	for k := range a {
		sum += float64(a[k] * b[k])
	}
	return sum
}

var errInterruptedEarly = errors.New("interrupted; nothing was asked or published")

// outcome is what the filter chain decided for one record; filter is empty for an accepted one.
type outcome struct{ filter, reason string }

// digest covers the finish reason and the content, each behind its length, as the cache's own does: no byte can move from one to the other, whatever bytes they hold.
func digest(reply cache.Entry) [sha256.Size]byte {
	h := sha256.New()
	for _, part := range []string{reply.FinishReason, reply.Content} {
		fmt.Fprintf(h, "%d:%s\n", len(part), part)
	}
	var sum [sha256.Size]byte
	copy(sum[:], h.Sum(nil))
	return sum
}

// writeSignals is write for a recipe with a bridge member: the filters judge every record first, the bridge scores the accepted ones, and then the files are written.
// A reply is judged, scored and written only as the very bytes the filters saw: the digest is held to on every read.
func writeSignals(ctx context.Context, rec *recipe.Recipe, store *cache.Cache, keys []string, out *dataset.Dir, stage *signalStage) (Summary, error) {
	chain := chainFor(rec)
	w, err := out.Create()
	if err != nil {
		return Summary{}, fmt.Errorf("output directory: %w", err)
	}
	defer w.Abort()
	w.CheckManifest = func(text []byte) error {
		if stage.client.Holds(text) {
			return errors.New("the manifest about to be written holds a text it must not")
		}
		return nil
	}
	read := func(i int) (cache.Entry, error) {
		reply, ok, err := store.Get(keys[i])
		if err != nil {
			return cache.Entry{}, fmt.Errorf("record %d: cache: %w", i, err)
		}
		if !ok {
			return cache.Entry{}, fmt.Errorf("record %d: its reply is no longer in the cache", i)
		}
		return reply, nil
	}
	outcomes := make([]outcome, len(keys))
	stage.sums = make([][sha256.Size]byte, len(keys))
	var accepted []int
	for i := range keys {
		if ctx.Err() != nil {
			return Summary{}, errInterruptedWrite
		}
		reply, err := read(i)
		if err != nil {
			return Summary{}, err
		}
		record := filter.Record{Index: i, Content: reply.Content, FinishReason: reply.FinishReason}
		setSources(&record, rec.Sample(i))
		verdict, err := chain.Apply(ctx, record)
		if err != nil {
			return Summary{}, fmt.Errorf("record %d: %w", i, err)
		}
		stage.sums[i] = digest(reply)
		if verdict.Accepted() {
			accepted = append(accepted, i)
		} else {
			outcomes[i] = outcome{verdict.Filter, verdict.Reason}
		}
	}
	signals, info, err := stage.compute(ctx, accepted)
	if err != nil {
		return Summary{}, err
	}
	summary := Summary{Records: len(keys)}
	for i := range keys {
		if ctx.Err() != nil {
			return Summary{}, errInterruptedWrite
		}
		reply, err := read(i)
		if err != nil {
			return Summary{}, err
		}
		if digest(reply) != stage.sums[i] {
			return Summary{}, fmt.Errorf("record %d: its reply in the cache changed during the run", i)
		}
		if o := outcomes[i]; o.filter != "" {
			summary.Rejected++
			err = w.Reject(dataset.Reject{Index: i, Filter: o.filter, Reason: o.reason, Raw: reply.Content})
		} else {
			summary.Accepted++
			var parsed qa.Reply
			var line qa.Record
			if parsed, err = qa.ParseReply(reply.Content); err == nil {
				line, err = storedRecord(i, rec.Sample(i), parsed)
			}
			if err == nil {
				line.Signals = signals[i]
				row := line.Line()
				// A row with the bridge's numbers is looked at as it will be written: valid numbers can be assembled into the token.
				if (line.Signals.Rerank != nil || line.Signals.Nearest != nil) && stage.client.Holds(row) {
					return Summary{}, fmt.Errorf("record %d: the dataset row about to be written holds a text it must not", i)
				}
				err = w.Keep(row)
			}
		}
		if err != nil {
			return Summary{}, fmt.Errorf("output directory: record %d: %w", i, err)
		}
	}
	manifest := described(rec)
	manifest.Bridge = &info
	manifest.Counts = dataset.Counts{Records: summary.Records, Accepted: summary.Accepted, Rejected: summary.Rejected}
	for _, stat := range chain.Stats() {
		manifest.Filters = append(manifest.Filters, dataset.NewFilterStat(stat.Name, stat.Checked, stat.Rejected))
	}
	if err := w.Commit(ctx, manifest); err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil && errors.Is(err, ctxErr) {
			return Summary{}, errInterruptedWrite
		}
		return Summary{}, fmt.Errorf("output directory: %w", err)
	}
	return summary, nil
}
