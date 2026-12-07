// Package runner turns a recipe into a dataset directory: fetch every reply, then filter and write in order.
package runner

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/cristiangirlea/datagen/internal/cache"
	"github.com/cristiangirlea/datagen/internal/dataset"
	"github.com/cristiangirlea/datagen/internal/filter"
	"github.com/cristiangirlea/datagen/internal/model"
	"github.com/cristiangirlea/datagen/internal/qa"
	"github.com/cristiangirlea/datagen/internal/recipe"
	"github.com/cristiangirlea/datagen/internal/schema"
)

// Options is one run; a nil Client means the default one.
type Options struct {
	Recipe   string
	Out      string
	Cache    string
	Parallel int
	Client   *model.Client
}

// Summary is what the command prints; unlike the manifest it differs between a first run and a rerun.
type Summary struct {
	Records   int
	Accepted  int
	Rejected  int
	Calls     int
	CacheHits int
}

// Run writes the dataset into Out once: a dataset that is there is never replaced, and a rerun of its recipe verifies it or finishes its publish.
func Run(ctx context.Context, opt Options) (Summary, error) {
	if opt.Parallel < 1 {
		return Summary{}, errors.New("parallel must be at least 1")
	}
	rec, err := recipe.Load(opt.Recipe)
	if err != nil {
		return Summary{}, err
	}
	// Both directories are tried before the first call: no model time is spent on a run that cannot be saved.
	// The output directory stays open from here to the publish: the path is not followed a second time.
	want := dataset.Expect{Recipe: rec.Hash}
	if rec.Kind == "qa" {
		want.Corpus = rec.Documents().SHA256
	}
	out, err := dataset.OpenFor(opt.Out, want)
	if err != nil {
		return Summary{}, fmt.Errorf("output directory: %w", err)
	}
	defer out.Close()
	store, err := cache.Open(opt.Cache)
	if err != nil {
		return Summary{}, fmt.Errorf("cache directory: %w", err)
	}
	defer store.Close()
	keys, count, err := fetch(ctx, rec, store, clientFor(opt.Client, rec.Kind == "qa"), opt.Parallel)
	if err != nil {
		return Summary{}, err
	}
	summary, err := write(ctx, rec, store, keys, out)
	if err != nil {
		return Summary{}, err
	}
	summary.Calls, summary.CacheHits = int(count.calls.Load()), int(count.hits.Load())
	return summary, nil
}

// clientFor is the client of a run. One whose prompts hold documents keeps the server's words out of its errors.
func clientFor(given *model.Client, documents bool) *model.Client {
	client := given
	if client == nil {
		client = model.NewClient()
	}
	if documents {
		quiet := *client
		quiet.HideResponseText = true
		client = &quiet
	}
	return client
}

// tally counts a phase's model calls and the replies the cache had; the workers share it.
type tally struct {
	calls, hits atomic.Int64
}

// each runs work for every index below n and stops at the first error.
func each(parent context.Context, n, parallel int, work func(ctx context.Context, i int) error) error {
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	var (
		next     atomic.Int64
		once     sync.Once
		firstErr error
		wg       sync.WaitGroup
	)
	// One worker per server slot: a worker has at most one request in flight.
	for range min(parallel, n) {
		wg.Go(func() {
			for ctx.Err() == nil {
				i := int(next.Add(1)) - 1
				if i >= n {
					return
				}
				if err := work(ctx, i); err != nil {
					once.Do(func() {
						firstErr = err
						cancel()
					})
					return
				}
			}
		})
	}
	wg.Wait()
	if parent.Err() != nil {
		return errors.New("interrupted; the replies received so far are cached")
	}
	return firstErr
}

// fetch leaves every reply in the cache and returns only the keys: the replies themselves can be large.
func fetch(ctx context.Context, rec *recipe.Recipe, store *cache.Cache, client *model.Client, parallel int) ([]string, *tally, error) {
	// Each worker writes only the slots of the indexes it took; the slice is read after every worker ended.
	keys := make([]string, rec.Records())
	count := &tally{}
	err := each(ctx, len(keys), parallel, func(ctx context.Context, i int) error {
		body, key, err := keyed(rec.Endpoint, rec.Model.FileSHA256, request(rec, i))
		if err == nil {
			err = ask(ctx, store, client, rec.Endpoint, key, body, count)
		}
		if err != nil {
			return fmt.Errorf("record %d: %w", i, err)
		}
		keys[i] = key
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	return keys, count, nil
}

// keyed is a request as it is sent, with its cache key.
func keyed(endpoint, fileSHA256 string, r model.Request) (body []byte, key string, err error) {
	body, err = r.Body()
	if err != nil {
		return nil, "", err
	}
	// Over the bytes that are sent: what the server sees and what the key covers cannot differ.
	return body, cache.Key(endpoint, fileSHA256, body), nil
}

// ask leaves the reply to the request in the cache, with a model call only when it is not there.
func ask(ctx context.Context, store *cache.Cache, client *model.Client, endpoint, key string, body []byte, count *tally) error {
	// An entry that cannot be used ends the run before any call for its record.
	_, ok, err := store.Get(key)
	if err != nil {
		return fmt.Errorf("cache: %w", err)
	}
	if ok {
		count.hits.Add(1)
		return nil
	}
	reply, err := client.Complete(ctx, endpoint, body)
	if err != nil {
		return err
	}
	// Stored even when the run is being cancelled: the reply is paid for. The write phase reads whichever reply the cache kept.
	if _, err := store.Put(key, cache.Entry{Content: reply.Content, FinishReason: reply.FinishReason}); err != nil {
		return fmt.Errorf("cache: %w", err)
	}
	count.calls.Add(1)
	return nil
}

func request(rec *recipe.Recipe, i int) model.Request {
	system, user := rec.Prompts(i)
	var messages []model.Message
	if system != "" {
		messages = append(messages, model.Message{Role: "system", Content: system})
	}
	messages = append(messages, model.Message{Role: "user", Content: user})
	raw, _ := rec.ReplySchema(i)
	return model.Request{
		Model:       rec.Model.ID,
		Messages:    messages,
		Temperature: rec.Sampling.Temperature,
		TopP:        rec.Sampling.TopP,
		MaxTokens:   rec.Sampling.MaxTokens,
		Seed:        rec.SeedFor(i),
		SchemaName:  rec.Name,
		Schema:      raw,
	}
}

// described is the part of a dataset's manifest that the recipe and its corpus decide: a run writes it, and the judge pass holds its input to it.
func described(rec *recipe.Recipe) dataset.Manifest {
	manifest := dataset.Manifest{
		Recipe:   dataset.RecipeInfo{SHA256: rec.Hash, Name: rec.Name, Kind: rec.Kind},
		Endpoint: rec.Endpoint,
		Model:    dataset.ModelInfo{ID: rec.Model.ID, FileSHA256: rec.Model.FileSHA256, Family: rec.Model.Family},
		Sampling: dataset.Sampling{
			Temperature: rec.Sampling.Temperature,
			TopP:        rec.Sampling.TopP,
			MaxTokens:   rec.Sampling.MaxTokens,
		},
		Seed: rec.Seed,
	}
	if rec.Kind == "qa" {
		// Other documents give other records: the directory of this dataset refuses them.
		manifest.Corpus = &dataset.CorpusInfo{SHA256: rec.Documents().SHA256, Documents: len(rec.Documents().Documents)}
	}
	return manifest
}

var errInterruptedWrite = errors.New("interrupted; every reply is cached and nothing was published")

// qaRecord is the record of data.jsonl that the tool builds from what it sampled and what the model replied.
func qaRecord(i int, sample recipe.Sample, reply qa.Reply) qa.Record {
	record := qa.Record{Index: i, Answerable: sample.Answerable, Categories: sample.Categories, Reply: reply}
	for _, document := range sample.Documents {
		record.DocumentIDs = append(record.DocumentIDs, document.ID)
	}
	return record
}

// Filters run here on every run, over cached and fresh replies alike, in record order.
// Each reply is read back from the cache, one at a time.
func write(ctx context.Context, rec *recipe.Recipe, store *cache.Cache, keys []string, out *dataset.Dir) (Summary, error) {
	isQA := rec.Kind == "qa"
	chain := filter.NewChain(filter.Complete{}, filter.Schema{Spec: rec.CompiledSchema()})
	if isQA {
		perRecord := func(i int) *schema.Schema {
			_, compiled := rec.ReplySchema(i)
			return compiled
		}
		// Quiet: a reason goes to rejects.jsonl beside the raw reply, and names nothing the reply says.
		chain = filter.NewChain(filter.Complete{Quiet: true}, filter.Schema{For: perRecord, Quiet: true}, filter.Grounded{}, filter.NewDuplicate())
	}
	w, err := out.Create()
	if err != nil {
		return Summary{}, fmt.Errorf("output directory: %w", err)
	}
	defer w.Abort()
	summary := Summary{Records: len(keys)}
	for i, key := range keys {
		if ctx.Err() != nil {
			return Summary{}, errInterruptedWrite
		}
		reply, ok, err := store.Get(key)
		if err != nil {
			return Summary{}, fmt.Errorf("record %d: cache: %w", i, err)
		}
		if !ok {
			return Summary{}, fmt.Errorf("record %d: its reply is no longer in the cache", i)
		}
		record := filter.Record{Index: i, Content: reply.Content, FinishReason: reply.FinishReason}
		var sample recipe.Sample
		if isQA {
			sample = rec.Sample(i)
			if sample.Answerable {
				record.Document = &sample.Documents[0]
			}
		}
		verdict, err := chain.Apply(ctx, record)
		if err != nil {
			return Summary{}, fmt.Errorf("record %d: %w", i, err)
		}
		switch {
		case !verdict.Accepted():
			summary.Rejected++
			err = w.Reject(dataset.Reject{Index: i, Filter: verdict.Filter, Reason: verdict.Reason, Raw: reply.Content})
		case isQA:
			summary.Accepted++
			var parsed qa.Reply
			if parsed, err = qa.ParseReply(reply.Content); err == nil {
				err = w.Keep(qaRecord(i, sample, parsed).Line())
			}
		default:
			summary.Accepted++
			err = w.Accept(reply.Content)
		}
		if err != nil {
			return Summary{}, fmt.Errorf("output directory: record %d: %w", i, err)
		}
	}
	manifest := described(rec)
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
