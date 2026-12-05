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
	"github.com/cristiangirlea/datagen/internal/recipe"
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
	out, err := dataset.Open(opt.Out, rec.Hash)
	if err != nil {
		return Summary{}, fmt.Errorf("output directory: %w", err)
	}
	defer out.Close()
	store, err := cache.Open(opt.Cache)
	if err != nil {
		return Summary{}, fmt.Errorf("cache directory: %w", err)
	}
	defer store.Close()
	client := opt.Client
	if client == nil {
		client = model.NewClient()
	}
	keys, calls, hits, err := fetch(ctx, rec, store, client, opt.Parallel)
	if err != nil {
		return Summary{}, err
	}
	summary, err := write(ctx, rec, store, keys, out)
	if err != nil {
		return Summary{}, err
	}
	summary.Calls, summary.CacheHits = calls, hits
	return summary, nil
}

// fetch leaves every reply in the cache and returns only the keys: the replies themselves can be large.
func fetch(parent context.Context, rec *recipe.Recipe, store *cache.Cache, client *model.Client, parallel int) ([]string, int, int, error) {
	n := rec.Records()
	// Each worker writes only the slots of the indexes it took; the slice is read after Wait.
	keys := make([]string, n)
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	var (
		next, calls, hits atomic.Int64
		once              sync.Once
		firstErr          error
		wg                sync.WaitGroup
	)
	// One worker per server slot: a worker has at most one request in flight.
	for range min(parallel, n) {
		wg.Go(func() {
			for ctx.Err() == nil {
				i := int(next.Add(1)) - 1
				if i >= n {
					return
				}
				key, hit, err := one(ctx, rec, store, client, i)
				if err != nil {
					once.Do(func() {
						firstErr = fmt.Errorf("record %d: %w", i, err)
						cancel()
					})
					return
				}
				keys[i] = key
				if hit {
					hits.Add(1)
				} else {
					calls.Add(1)
				}
			}
		})
	}
	wg.Wait()
	if parent.Err() != nil {
		return nil, 0, 0, errors.New("interrupted; the replies received so far are cached")
	}
	if firstErr != nil {
		return nil, 0, 0, firstErr
	}
	return keys, int(calls.Load()), int(hits.Load()), nil
}

func one(ctx context.Context, rec *recipe.Recipe, store *cache.Cache, client *model.Client, i int) (key string, hit bool, err error) {
	body, err := request(rec, i).Body()
	if err != nil {
		return "", false, err
	}
	// Over the bytes that are sent: what the server sees and what the key covers cannot differ.
	key = cache.Key(rec.Endpoint, rec.Model.FileSHA256, body)
	// An entry that cannot be used ends the run before any call for its record.
	_, ok, err := store.Get(key)
	if err != nil {
		return "", false, fmt.Errorf("cache: %w", err)
	}
	if ok {
		return key, true, nil
	}
	reply, err := client.Complete(ctx, rec.Endpoint, body)
	if err != nil {
		return "", false, err
	}
	// Stored even when the run is being cancelled: the reply is paid for. The write phase reads whichever reply the cache kept.
	if _, err := store.Put(key, cache.Entry{Content: reply.Content, FinishReason: reply.FinishReason}); err != nil {
		return "", false, fmt.Errorf("cache: %w", err)
	}
	return key, false, nil
}

func request(rec *recipe.Recipe, i int) model.Request {
	system, user := rec.Prompts(i)
	var messages []model.Message
	if system != "" {
		messages = append(messages, model.Message{Role: "system", Content: system})
	}
	messages = append(messages, model.Message{Role: "user", Content: user})
	return model.Request{
		Model:       rec.Model.ID,
		Messages:    messages,
		Temperature: rec.Sampling.Temperature,
		TopP:        rec.Sampling.TopP,
		MaxTokens:   rec.Sampling.MaxTokens,
		Seed:        rec.SeedFor(i),
		SchemaName:  rec.Name,
		Schema:      rec.Schema,
	}
}

var errInterruptedWrite = errors.New("interrupted; every reply is cached and nothing was published")

// Filters run here on every run, over cached and fresh replies alike, in record order.
// Each reply is read back from the cache, one at a time.
func write(ctx context.Context, rec *recipe.Recipe, store *cache.Cache, keys []string, out *dataset.Dir) (Summary, error) {
	chain := filter.NewChain(filter.Complete{}, filter.Schema{Spec: rec.CompiledSchema()})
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
		verdict, err := chain.Apply(ctx, filter.Record{Index: i, Content: reply.Content, FinishReason: reply.FinishReason})
		if err != nil {
			return Summary{}, fmt.Errorf("record %d: %w", i, err)
		}
		if verdict.Accepted() {
			summary.Accepted++
			err = w.Accept(reply.Content)
		} else {
			summary.Rejected++
			err = w.Reject(dataset.Reject{Index: i, Filter: verdict.Filter, Reason: verdict.Reason, Raw: reply.Content})
		}
		if err != nil {
			return Summary{}, fmt.Errorf("output directory: record %d: %w", i, err)
		}
	}
	manifest := dataset.Manifest{
		Recipe:   dataset.RecipeInfo{SHA256: rec.Hash, Name: rec.Name, Kind: rec.Kind},
		Endpoint: rec.Endpoint,
		Model:    dataset.ModelInfo{ID: rec.Model.ID, FileSHA256: rec.Model.FileSHA256},
		Sampling: dataset.Sampling{
			Temperature: rec.Sampling.Temperature,
			TopP:        rec.Sampling.TopP,
			MaxTokens:   rec.Sampling.MaxTokens,
		},
		Seed:   rec.Seed,
		Counts: dataset.Counts{Records: summary.Records, Accepted: summary.Accepted, Rejected: summary.Rejected},
	}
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
