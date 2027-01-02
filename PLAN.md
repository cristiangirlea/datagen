# datagen: synthetic data for evals and fixtures, generated on this machine

This file is the work queue for the `datagen` repository. Written 2026-10-01. A session starts
by reading it, takes the first unchecked phase whose prerequisites are done, delivers it as one
pull request, and updates this file in that same PR.

## Why this repository exists

Several projects need data that does not exist yet and is tedious to write by hand:

| Consumer | What it needs |
|---|---|
| `php-python-ai-bridge` | Questions paired with their source documents to measure recall@k before and after reranking. |
| `hrn-evals` | Generated coding scenarios with test gates for a realistic application, alongside the existing hand-written suites. |
| an invoicing app | Invoices per country (RO e-Factura, UK MTD) with valid structure, for tests and demos. |
| a job-search app | Job postings and candidate profiles for matching and scoring tests, without real people's data. |

Hosted models cost money per run and there is no API key yet, so generation runs on the local
model served by `inference`. That is the right fit anyway: generation is bulk work where volume
matters more than the last bit of quality, and the filters below decide what is kept.

## Boundaries

- **Inside this repository:** the pipeline, recipes (what to generate and how), the filter
  chain, and dataset manifests.
- **Not here:** model serving (`inference`), embedding, reranking and redaction
  (`php-python-ai-bridge`), the eval engine (`hrn eval` in `harness`), eval suites
  (`hrn-evals`, which receives generated suites as files).

## Contracts

| With | Contract |
|---|---|
| Model | OpenAI-compatible `POST /v1/chat/completions` with `response_format` set to a JSON Schema. `llama-server` turns the schema into a grammar, so output that does not match it cannot be sampled. Any endpoint works: the local one first, a hosted one later. |
| Bridge | `POST /v1/jobs {"task": "embed" \| "rerank" \| "redact", "input": ...}`, then poll `GET /v1/jobs/{id}`; `POST /v1/jobs/{id}/cancel` when a run stops. Every route takes a Bearer token, from `DATAGEN_BRIDGE_TOKEN` (at least 32 characters), sent only to the recipe's endpoint (plain `http` only to a loopback address). `embed` vectors are 384-dimensional and unit length. |
| Consumers | A dataset directory: `data.jsonl` (accepted records), `rejects.jsonl` (each rejected record with the filter and reason), `manifest.json` (recipe hash, model id and file hash, sampling parameters, seed, counts, acceptance rate per filter, and the SHA-256 of the other two files: a dataset is complete when they match). |

## The pipeline

```
recipe ─► source ─► sample (seeded) ─► generate (schema-constrained) ─► filters ─► dataset dir
                                              │                             │
                                     cache by content hash        grounded · dedup · judge · redact
```

- **Recipe:** a JSON file in the style of an `hrn eval` spec. Three kinds to start:
  `qa` (questions and answers over documents, single- or multi-turn, with weighted categories
  such as question type, user persona and phrasing, so the set is diverse on purpose),
  `task` (agent tasks with a gate command, written out as an `hrn-evals` suite) and `record`
  (structured records against a schema: an invoice, a job posting, a profile).
- **Cache:** every model call is stored under the SHA-256 of endpoint, model file hash, messages,
  schema, sampling parameters and seed. A rerun, or a restart after a crash, costs no model calls
  for work already done, and the same seed reproduces the same dataset.
- **Concurrency:** as many requests in flight as the server has slots (`--parallel`). On one GPU,
  throughput comes from the server batching concurrent requests, not from the client.

## Filters (each reject is kept with its reason)

1. **Grounded** (`qa`): the answer must be supported by its source passage. Two signals: the
   bridge's `rerank` score of answer against passage (a small cross-encoder, a weak signal on its
   own) and the judge. Thresholds are calibrated against hand labels, never guessed.
2. **Dedup** rejects exact question repeats. With the bridge enabled, datagen uses the
   vectors from `embed` to record the highest cosine similarity to an earlier accepted
   question for review.
3. **Judge:** a model from a **different family** than the generator scores each record against
   the recipe's rubric. A model grading its own output shares its blind spots. Both models do not
   fit in 20 GB of VRAM together, so judging is a second pass over the generated file.
4. **Redact / validate** (per recipe): fixtures that will be committed are checked with the
   bridge's `redact` so nothing real-looking slips in; `record` recipes are validated by the
   consumer's own validator where one exists (an invoicing app's UBL builder, for example).

## Decisions (with the reason, so they are not re-litigated)

| Decision | Choice | Why |
|---|---|---|
| Language | **Go**, standard library only, like `hrn` | The pipeline waits on the GPU almost all of the time, so a faster language buys nothing; what it needs is many requests in flight, restartability and a single static binary for the cluster. The ML-library work (embeddings, rerank, redaction) already exists in Python in the bridge and is called over HTTP, not rewritten. Rust was considered and rejected: no speed to gain, much slower iteration. |
| Structured output | Grammar-constrained decoding (`response_format` JSON Schema) | Malformed output cannot happen, so retries are only for network and timeouts. A parse-and-retry loop wastes GPU time and biases the set towards easy records. |
| Storage | Files: JSONL plus a manifest, versioned by directory | Every consumer reads files (`hrn eval`, test fixtures). MLflow or a database adds a service to keep running for no reader that needs it. |
| Orchestration | None at first: one process, the cache makes it restartable | A queue (Postgres `SKIP LOCKED`, as in hrn-server) is added only when runs move to the cluster in P4. |
| QA filters | Leave both score cut-offs disabled. Keep Gemma as a separate review pass. | On the provisional P2 sample, every rerank or similarity cut-off that rejected any records produced at least as many wrong rejections as correct ones. Gemma disagreed with the proposed grounding labels on 7 of 50 records. |
| Model | Generator **gpt-oss-20b** (MXFP4, fully on the GPU); judge **Gemma 4 26B-A4B**, a second pass with that model loaded; Ornith-1.5-9B as the alternative generator. Chosen 2026-10-01, replacing Gemma 4 26B as generator. | No hosted API key yet. Measured on this PC (`inference` PLAN.md, the agent benchmark's results): gpt-oss-20b is the fastest model that passes nearly every eval task (164 t/s decode, 20/21) and produced valid schema-shaped QA records 8 of 8 at about 11,000 an hour; Gemma 4 26B passes as often but runs 4× slower because it does not fit in VRAM, which matters less for a judge that writes short verdicts. Generator and judge come from different families (OpenAI, Google), so the judge does not share the generator's blind spots. Both Apache-2.0 (Ornith is MIT), so the data can be used for anything, including training, later. |

## Phases (one PR each; a phase is done only when its definition of done was observed)

### [x] P0: facts
- [x] `inference` Phase 1 measured (2026-10-01, details in its PLAN.md): `scripts/serve.sh` there
  serves `http://127.0.0.1:8081/v1` with 4 slots of 8k context; about 100 t/s total at 4
  concurrent requests (about 45–50 t/s for one), so roughly 2,000 QA records an hour before
  filtering. Two client rules come from it: send
  `"chat_template_kwargs": {"enable_thinking": false}` (otherwise Gemma 4 spends the token
  budget reasoning and returns empty content), and keep `--parallel` at 4. The seed alone does
  not make runs reproducible under concurrency; the cache does.
- [x] Generator measured (2026-10-01): gpt-oss-20b on the same server settings (4 slots, `--jinja`,
  nothing on the CPU) returned a valid record for the QA schema 8 times out of 8 with thinking off,
  median 58 output tokens, about 11,000 records an hour at 4 concurrent requests, on a short
  passage. Ornith-1.5-9B: 8 of 8, about 6,650 an hour. Longer passages lower both; P1 measures
  the real rate. gpt-oss-20b also reads `"reasoning_effort": "low"` from `chat_template_kwargs`;
  send it beside `enable_thinking: false`, since each model family reads its own key.
- [x] The first consumer and its size, chosen 2026-12-08: a retrieval eval for the bridge (P3),
  about 300 accepted QA pairs. The corpus is the documentation of `php-python-ai-bridge` and
  `harness` (each one's `README.md` and the Markdown under `docs/`: 37 files, about 1 MB on
  2026-12-08), both public under the MIT licence, which allows this use; a dataset that copies
  their text keeps their notice. The files are cut into sections under the bridge's limit of 8192
  characters at their headings when the corpus is built (P2), which gives well over the hundred
  documents 300 questions need.
- [x] The format of the 50 hand-labelled samples (the calibration set for P2), agreed 2026-12-08:
  `labels.jsonl`, one object per labelled record of a generated `qa` dataset's `data.jsonl`,
  with exactly `index`, `grounded` (the document supports the answer; for an unanswerable
  record, none of its documents answers the question) and `duplicate_of` (the `index` of an
  earlier record that asks the same thing, or `null`). `datagen calibrate` reads it.
- **Done when:** this section lists the endpoint, its measured throughput, the corpus and its
  licence, and the target size.

### [x] P1: the skeleton
- `datagen run <recipe.json> -o <dir>`; recipe kind `qa`, single-turn; schema-constrained
  generation; the content-addressed cache; the manifest; `--parallel` matching the server.
- **Done when:** a second run of the same recipe makes zero model calls and writes a
  byte-identical `data.jsonl`, and a run killed halfway finishes on restart without regenerating
  what was done.
- Delivered so far (the skeleton without the `qa` kind): `datagen run` with `--parallel` and
  `--cache`; recipe kind `record`; schema-constrained calls with the P0 client rules; the
  content-addressed cache; the dataset directory with its manifest; two filters, `complete` (a
  reply cut off at `max_tokens`, or empty) and `schema` (the reply checked against the recipe's
  schema again). A dataset directory is written once ("versioned by directory", as decided
  above): each file is put in place by a hard link and nothing is replaced. A rerun of the same
  recipe verifies the dataset that is there and finishes a publish that stopped; a changed
  recipe needs a new directory, or the three files removed. The output and the cache directory
  need a filesystem with hard links. What the tests show, against a fake model server and not
  yet a real model: a second run of the same recipe makes zero requests and leaves `data.jsonl`,
  `rejects.jsonl` and `manifest.json` as they are, and into another directory writes the same
  bytes; a run whose server fails halfway, and a process killed after part of its replies were
  cached, both finish on the next run and request only the seeds that were not answered before.
- Delivered since: recipe kind `qa`, single-turn. A corpus file beside the recipe (JSONL, read
  only inside the recipe's folder); every record's document, and one value of each weighted
  category, drawn from the seed and the record index through SHA-256, so a recipe samples the
  same on any machine and Go version; an exact share of deliberately unanswerable records over
  several documents; the schema of the reply owned by the tool (`question`, `answer`, `quote`;
  `question` alone when unanswerable); the document id attached by the tool, never asked of the
  model; the corpus hash in the manifest, so a changed corpus is another dataset. Against the
  fake model server: a second run makes zero requests and leaves the three files as they are.
- Observed against the local server (2026-12-07), with the example `qa` recipe (`handbook`, 40
  records, `--parallel 4`) and the model the server had loaded, Gemma 4 26B-A4B (Q4_0), as the
  generator: 40 model calls in 69 s, about 2,090 records an hour, 39 accepted and 1 rejected (an
  exact duplicate question). A second run made 0 model calls and left the three files as they
  were; a run into a new directory wrote the same bytes. A run killed after 30 s (seed 8, a fresh
  cache) had cached 19 replies and left no temporary file; the restart made only the 21 calls
  left, and its `data.jsonl` is byte for byte what a run reading only the cache writes. The rate
  of the chosen generator, gpt-oss-20b, is recorded in P2.

### [x] P2: the filters
- Grounded, dedup and judge, with `rejects.jsonl` and per-filter counts in the manifest.
- Compare the two bridge signals and the judge against 50 labelled records from the accepted
  set. Report precision and recall for each filter separately.
- **Done when** the measurements and the decision for each score are recorded. Leave a
  cut-off disabled when the measurements do not support automatic rejection.
- Delivered so far, without the bridge and without thresholds: `grounded` as a verbatim check
  (the quote of an answerable record must be in its document byte for byte); `duplicate` as
  exact dedup (a question byte-identical to an earlier accepted one); and the judge pass,
  `datagen judge`, a second run over a generated `qa` dataset that writes a judged dataset
  directory. The judge is refused unless its family, model id and model file differ from the
  generator's. Its verdicts are booleans: an answerable record is kept when its answer is
  supported by its document, an unanswerable one when none of its sampled documents answers it;
  a reply that is cut off or does not fit its schema rejects the record. Rejects and per-filter
  counts are in `rejects.jsonl` and the manifest, the judge's beside generation's.
- Delivered since: the bridge signals, recorded and not acted on. A `qa` recipe with a `bridge`
  member records on each accepted record the `rerank` score of its answer against its document
  (answerable records) and the highest `embed` similarity of its question to an earlier accepted
  question, with that record's index; the manifest names the bridge endpoint and both model
  names. Bridge results are cached under endpoint, task and exact input, and the judge pass
  carries the numbers through. The first tests used a scripted fake bridge.
- Delivered since: `datagen calibrate`, which reads the hand labels beside a generated dataset
  (and its judged one) and prints, for every `rerank_score` and `nearest_similarity` a labelled
  record carries as the cut-off, what grounding and dedup would reject, with precision and
  recall, and the same for the judge's rejections. It chooses no threshold. Tested against
  invented labels on datasets of the fake model server and fake bridge.
- Delivered since: `datagen corpus`, which builds a corpus file from Markdown files and
  directories: cut before every heading outside a fenced code block, a section still over
  `--max-chars` (default and highest 8192) cut at blank lines, then lines, then characters, and
  packed greedily; ids are the file path, `#` and the number in that file. Written once, checked
  with the corpus parser before it is published.
- Delivered since: `grounded` finds the quote as a passage of the document instead of only byte
  for byte. A quote that is not in the document as it is still counts when it reads the same
  with every run of white space as one space (and none around the quote), U+2010 to U+2015 and
  U+2212 as `-`, U+2018, U+2019, U+201A, U+201B, U+2032 as `'` and U+201C, U+201D, U+201E,
  U+201F, U+2033 as `"`; nothing else is equal (not case, not Markdown marks, not U+2026). The
  record's quote in `data.jsonl` is then the first matching passage in the document's exact
  bytes, so the judge pass and `calibrate` keep checking their input byte for byte. Reject
  reasons, manifest and cache keys are unchanged. Measured: over two runs of 20 records with
  gpt-oss-20b the byte-for-byte check rejected 12 and 9 answerable records, of which 9 and 6
  match under this rule. This is still a check of the quote, not a threshold.
- Delivered since: Markdown marks count for nothing in that comparison, on either side:
  backticks, asterisks, and a link's brackets and target when the link opens and closes on one
  line; every word must still be there in order, and underscores, list markers and table bars stay
  differences. A code fence's info string is a word like any other: telling it from text takes the
  words around it, every rule tried for that let some quote drop a word of its own, and it would
  match one record more. Measured on two runs of 360 records with gpt-oss-20b over the bridge's
  and the harness's documentation: `grounded` rejected 77 and 68
  answerable records, of which 32 and 28 match under this rule, each with the same letters and
  digits as its passage. A sentence in the prompt asking the model to keep the marks did not
  help (34 such rejects became 28, and ten more replies ran past `max_tokens`): the model adds
  marks as often as it drops them.
- Measured with four slots per model. The gpt-oss-20b server log spans 1,097.785 s from the
  first request starting to the last reply finishing in the 360-record batch (three earlier
  requests excluded), or 1,181 records per hour before filtering. The rebuild reused all 360
  replies and the real bridge's scores, requesting new scores as needed. It kept 311 records
  (239 answerable, 72 unanswerable) after 3 incomplete replies and 46 quote failures.
- Gemma 4 26B-A4B judged those 311 records in 552.340 s after loading, or 2,027 records per
  hour. It made 383 calls, one per answerable record and two per unanswerable record. It kept
  280 and rejected 31 (26 answers judged unsupported and 5 questions judged answerable).
  With the server stopped, a repeat used 383 cache hits and made zero calls. The three
  dataset files kept the same hashes and modification times.
- **Sampling for the 50 provisional labels.** Exclude the first accepted
  record, which has no earlier question. Take the 10 highest `nearest_similarity` values
  (9 answerable, 1 unanswerable), then remove those records from both pools. Sort the 230
  remaining answerable records by increasing `rerank_score` and take zero-based positions
  `floor(j * 229 / 30)` for `j` from 0 through 30. Of the 70 remaining unanswerable records,
  take the 9 smallest SHA-256 digests of ASCII `datagen-sample-1/` followed by the unpadded
  decimal index without a newline. Break ties by increasing record index throughout.
  This deliberately oversamples similar questions. The sample is nonrandom and its shares
  cannot be extrapolated to the dataset.
- Reranking covers the 40 answerable records. The judge and similarity each cover all 50.
  Reranking and the judge target the 8 answers labelled unsupported. Similarity targets
  the 5 questions labelled duplicates. Each row measures one filter in isolation on the
  original scores or verdicts. The peak rows maximize F1 (the harmonic mean of precision and
  recall) across the 40 rerank or 50 similarity cut-offs tested by `calibrate` on this same
  sample. The two round numbers are additional examples.

  | Rejection rule | Correct rejects | Wrong rejects | Missed | Precision | Recall |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Judge verdict | 3 | 2 | 5 | 60.0% | 37.5% |
  | Rerank `< 0.1` | 3 | 8 | 5 | 27.3% | 37.5% |
  | Rerank `< 6.822919845581055` (peak F1) | 7 | 17 | 1 | 29.2% | 87.5% |
  | Similarity `>= 0.9` | 1 | 1 | 4 | 50.0% | 20.0% |
  | Similarity `>= 0.7288520012009998` (peak F1) | 5 | 7 | 0 | 41.7% | 100.0% |

- **Decision.** Keep the quote check and exact duplicate check. Record rerank scores and
  similarity for inspection without rejecting on either score. Keep the 311 accepted records
  as the generation output. Gemma's 280 kept records and 31 rejections are a separate review.
- **The judge gives a reason before its verdict (2026-12-25, issue #32).** The numbers above are
  from a judge that replied with the verdict alone. The same 311 records, judged again by the same
  model with a reason first: 256 kept and 55 rejected (45 answers and 10 questions), where the
  verdict alone rejected 31 (26 and 5). No reply was cut off at 400 tokens. On the 40 labelled
  answerable records:

  | Judge | Correct rejects | Wrong rejects | Missed | Precision | Recall |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Verdict alone | 3 | 2 | 5 | 60.0% | 37.5% |
  | Reason first | 5 | 4 | 3 | 55.6% | 62.5% |

  Three of the four wrong rejects answer only half of their question. None of the 10 labelled
  unanswerable records was rejected either way, so the sample does not measure those verdicts.
  The sample is small and nonrandom.
- **The example prompt asks for one thing only (2026-12-25, issue #35).** The recipe of the 360
  records was run again with one change to its prompt: "Ask for one thing only, never two
  questions in one. Give the answer; it must answer the whole question directly." Both sets were
  judged with a reason before the verdict. A question counts as two-part when it has two question
  marks, or when "and" is followed by a question word or an auxiliary verb; the rule was fixed
  before the second run. The second run had two slots instead of four and no bridge, which only
  scores records.

  | Answerable records | Before | One thing only |
  | --- | ---: | ---: |
  | Accepted by the generation filters | 239 | 244 |
  | Two-part questions | 22 | 2 |
  | Rejected by the judge | 45 (18.8%) | 36 (14.8%) |
  | Kept | 194 | 208 |

  The share of questions counted as two-part fell from 9.2% to 0.8%. The fall in rejects can be chance: of the 219 records
  accepted both times, 30 were rejected only before and 20 only after (sign test, p = 0.20), and
  the judge had kept 18 of the 22 two-part questions. "Why" questions stay the weakest type, with
  15 of 29 rejected before and 12 of 31 after.
- **`complete` rejects an unfinished answer (2026-12-30, issue #38).** An answer that ends with a
  colon or leaves a code block open announces content it does not give; the content is often only
  in the quote. The server reports a normal finish, and the judge sees the quote and mostly keeps
  the record. The replies of the two runs above, filtered again from the cache:

  | Answerable records | First prompt | One thing only |
  | --- | ---: | ---: |
  | Accepted before the check | 239 | 244 |
  | Unfinished answers among them | 12 | 11 |
  | Of those, kept by the judge | 10 | 9 |

  Of the 40 labelled answers it rejects three, of which one is labelled unsupported. The other two
  (39 and 265) are supported and end in a dangling "The document states:" or "Yes, it does:".
  The check stays in `complete`: a filter of its own would change the list of filters in the
  manifest, and the judge pass would refuse every earlier dataset.
- **One verdict of the judge, not two (2026-12-30).** The labels call a supported answer to half of
  a question grounded, and the judge rejects some of those. A trial asked it for two verdicts in one
  reply, support and completeness. On the 40 labelled answers, with completeness marked by hand
  before the trial, either way rejected 9 of the 13 that are unsupported or incomplete and none of
  the others. Of the unsupported ones alone, two verdicts found 4 of 8 and one verdict 5. One
  wording was tried. The judge keeps its single verdict.
- The sample was drawn after generation. These results cannot assess the 49 records
  rejected during generation or estimate precision and recall for the whole pipeline.
- Bridge input limit.
  A document over 8192 characters stops a bridge run, since `rerank` takes no longer text.
  Decided 2026-12-08: the corpus is built so that no document is longer, cut at headings (and,
  for a section still too long, at paragraphs, then lines), so every document is scored whole;
  a run keeps stopping on a longer one, which is then the recipe author's error.

### [x] P3: the consumers
- [x] Bridge [source retrieval evaluation](https://github.com/cristiangirlea/php-python-ai-bridge/blob/f2ece843bd2b397bc429bb8628f936ee63cde9e1/docs/testing.md#source-retrieval-for-generated-questions)
  on the P2 generation output before the judge pass. Of 311 accepted questions, 239 had a
  reference document and 72 had none. Only the 239 count toward recall. The local ONNX run
  searched all 400 documents with `embed`, then reranked the first 20 per question. The source
  appeared in 219 shortlists. The other 20 questions count as misses in both columns.

  | Source hits out of 239 | Embed | Embed then rerank |
  | --- | ---: | ---: |
  | Top 1 | 119 | 153 |
  | Top 5 | 183 | 207 |
  | Top 10 | 204 | 217 |

  The bridge's [CI tests](https://github.com/cristiangirlea/php-python-ai-bridge/blob/f2ece843bd2b397bc429bb8628f936ee63cde9e1/tests/python/test_retrieval_measure.py)
  generate a small dataset at runtime and check scoring and the offline worker. The full
  ONNX comparison is informational. A different document that answers the question receives
  no credit in this measure.
- [x] The [booking recipe](examples/docks.json) supplies fixed requirements and test commands
  for four generated coding tasks. The [booking suite](https://github.com/cristiangirlea/hrn-evals/blob/82cc7926b6d3eb3318014d01e2f825fc24e8f4d3/suites/golden/docks.json)
  covers cancellation, rescheduling, availability and usage. Its [offline CI tests](https://github.com/cristiangirlea/hrn-evals/blob/82cc7926b6d3eb3318014d01e2f825fc24e8f4d3/scripts/docks_test.go)
  run the checks against the unchanged service, a working implementation and ten faulty
  variants. The [first local comparison](https://github.com/cristiangirlea/hrn-evals/pull/153)
  ran each task once on each of two agents. Both passed all four. Live runs stay outside CI.
- [x] [Invoice inputs](examples/invoices.json) for two markets. The consuming application's
  CI tests six Romanian and six UK records. It computes amounts, runs the country validators
  and checks that writing and reading UBL preserves all 45 lines and the invoice totals.
  Two missing-identifier controls exercise rejection. No documents go to a filing service.
- [x] [Job postings](examples/postings.json) for matching tests. A local run produced six
  distinct full-time postings, two per occupation. The consuming application's CI scores them
  against three fictional profiles. Each profile's own two postings must rank above the other
  four, and a skill removed from a posting must stop matching. It also checks employer
  exclusions and salary limits. The occupations are far apart, so this says nothing about
  ranking close alternatives.
- [x] [Multi-turn QA](examples/followups.json). A recipe requests one to four turns
  per conversation. One call generates the history and final turn together. Keeping the
  last question at the top level preserves single-turn datasets and lets a follow-up
  have no answer even when its history has evidence. Earlier answers quote the first
  sampled document. Duplicate checks and bridge embeddings use the conversation up to
  the last question, without quotes or the final answer. The judge reviews history too.
  An early prompt produced two invented dates despite matching quotes. With the revised
  prompt, 10 of 12 two-turn conversations passed generation on the fictional handbook.
  All 18 quotes matched. The separate judge kept all eight with final answers and
  rejected both without. These counts do not measure semantic accuracy.
- **Done when:** each consumer runs its new eval or tests on generated data in its own CI.

### [ ] P4: in the cluster
- A nightly job on the local cluster (or a job type on hrn-server once it exists).
- The model stays on the Windows host: GPU access from k3d containers on Docker Desktop is not
  available for this AMD card, so the cluster calls the host's endpoint, through a forwarder in the
  pod (docs/nightly.md, "Limits to respect"). Revisit only if `inference` moves to a Linux host.
- Prerequisite, offline: `datagen diff` verifies two dataset directories and reports the
  added, removed and changed accepted records and the manifest members that differ, as JSON.
  Its tests use synthetic datasets only.
- The nightly steps, their dry run and the evidence that closes this phase are designed in
  [docs/nightly.md](docs/nightly.md). The local `datagen nightly` wrapper picks the latest
  earlier manifest-present night, checks compatibility before generation and verifies retries
  without replacing reports. It refuses recipes that ask for redaction and earlier nights that
  were redacted, since nothing here redacts yet. Its synthetic dry run is in the CLI tests.
- The nightly job was scheduled on 2027-01-02, on the maintainer's own cluster; its manifests are not in
  this repository. Still to do: two nights that it started, compared.
- **Done when:** a scheduled run writes a dataset and the next night's run is diffed against it. Tests, a dry run and runs started by hand do not count.

## Left out on purpose

- Fine-tuning datasets: no measured need yet (the same rule as in `inference`).
- A web UI or API: the consumers are programs and CI jobs; a CLI and files serve them.
- Any real personal data as a seed. Profiles, invoices and postings are synthetic from the start.
