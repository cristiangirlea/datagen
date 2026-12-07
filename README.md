# datagen

Synthetic data for evals and test fixtures, generated with a local model: question/answer sets
for retrieval evals, agent tasks for [hrn-evals](https://github.com/cristiangirlea/hrn-evals),
and structured records (invoices, job postings) for application tests.

It calls a model through any OpenAI-compatible endpoint (served locally by
[inference](https://github.com/cristiangirlea/inference)). Every model call is cached by content
hash, so runs are restartable and reproducible. It does not call
[php-python-ai-bridge](https://github.com/cristiangirlea/php-python-ai-bridge) yet: embeddings,
reranking and redaction through the bridge are planned for the later filters (see
[PLAN.md](PLAN.md)).

[PLAN.md](PLAN.md) is the work queue. Built so far: the runner for `record` recipes (structured
records against a schema) and for `qa` recipes (questions and answers over a corpus of
documents), and the judge pass, in which a second model checks a `qa` dataset. Not built yet:
agent-task recipes (`task`), multi-turn `qa`, the bridge-backed signals (a rerank score for
grounding, dedup by embedding) and thresholds calibrated against hand labels.

## Usage

Go 1.26, standard library only:

```
go build ./cmd/datagen
```

Then put the SHA-256 of your model file into the recipe, in place of
`REPLACE-WITH-THE-SHA256-OF-THE-MODEL-FILE` in `examples/postings.json` (see `model.file_sha256`
below). Until then the example is refused before any request. One of these prints the hash:

```
sha256sum model.gguf                                 # Git Bash, Linux
(Get-FileHash model.gguf -Algorithm SHA256).Hash     # PowerShell
```

Then run it:

```
./datagen run examples/postings.json -o out/postings
```

`datagen run <recipe.json> -o <dir> [--parallel N] [--cache DIR]`

(`datagen judge` is the second command: see "The judge pass".)

- `-o` is the dataset directory, created when missing. It is written once: a run never replaces
  a dataset that is there (see "The dataset directory"). Other files in it are left alone. A
  directory that holds another recipe's dataset is refused before any model call, and so is one
  that holds `data.jsonl`, `rejects.jsonl` or `manifest.json` without a manifest written by this
  tool, or anything but a regular file at one of the three names. The directory is opened once,
  before the first model call, and the dataset goes into that directory even if the path leads
  elsewhere by the end of the run. Like the cache, it needs a filesystem with hard links; both
  directories are tried for one before the first model call.
- `--parallel` is the number of requests in flight; keep it at the server's slots (default 4).
- `--cache` is the model-call cache (default `.cache`). It needs a filesystem with hard links
  (NTFS, ext4 and the like; not FAT or exFAT): an entry is published by a link, so the first
  reply stored for a request stays, and a killed run leaves no half entry. The tool never
  repairs, replaces or removes an entry. One that cannot be used (a damaged file, another
  program's file or a directory at its name) fails the run before any model call for that
  record, with `entry <path inside the cache> ...; remove it and run again`: remove that file
  and run again, and the one reply is asked for once more.

It prints one line, for example `6 records, 5 accepted, 1 rejected, 6 model calls, 0 cache hits`,
and exits 0 when the run completed: a rejected record is a result, not a failure. A second run
of the same recipe makes no model call: into the same directory it verifies the dataset that is
there and writes nothing, into another it writes the same bytes. A run that failed or was
stopped picks up where it ended.

### A recipe

[examples/postings.json](examples/postings.json) is a complete one. The shape:

```json
{
  "kind": "record",
  "name": "postings",
  "endpoint": "http://127.0.0.1:8081/v1",
  "model": {"id": "gpt-oss-20b", "file_sha256": "<the 64 hex characters of your model file's SHA-256>"},
  "sampling": {"temperature": 0.8, "top_p": 0.95, "max_tokens": 512},
  "seed": 42,
  "system": "Every company and person is invented.",
  "prompt": "Write a job posting for a {{role}} in {{city}}.",
  "inputs": [{"role": "welder", "city": "Northbridge"}],
  "per_input": 2,
  "schema": {
    "type": "object",
    "properties": {"title": {"type": "string", "minLength": 3}},
    "required": ["title"],
    "additionalProperties": false
  }
}
```

- Every input is generated `per_input` times; record `i` is sent with `seed + i`.
- `{{name}}` in `prompt` and `system` is filled from the input.
- `schema` is sent as the response format and every reply is checked against it again. The
  checker knows `type`, `properties`, `required`, `additionalProperties`, `items`, `enum`,
  `const`, `minLength`, `maxLength`, `minimum`, `maximum`, `minItems` and `maxItems`; a recipe
  whose schema uses another rule is refused, so that nothing goes unchecked.
- Numbers are compared exactly, within one range: at most 400 significant digits and a decimal
  exponent from -400 to 400 in scientific notation (`10e399` is `1e400` and in range; zero always
  is). Arrays and objects nest at most 512 levels. Outside either limit a recipe is refused and a
  reply is rejected.
- `model.file_sha256` is required and stated by you: the SHA-256 of the model file the endpoint
  serves, 64 hex characters. It is part of the cache key and of the manifest, so replies of
  another build of the model are never reused. The tool cannot check it against the server.
  Compute it with `sha256sum model.gguf` (Git Bash, Linux) or
  `(Get-FileHash model.gguf -Algorithm SHA256).Hash` (PowerShell), and put it where the example
  has its placeholder.
- `endpoint` includes the API base path (`/v1`); the request goes to `<endpoint>/chat/completions`.
  It holds no credentials, `?` or `#`, and is at most 2048 bytes; `model.id` is at most 256 bytes.
- Every request switches reasoning off
  (`"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}`); a recipe
  cannot change that.
- The cache key is the hash of the request exactly as it is sent, with the endpoint and the model
  file hash. Spacing in the recipe's `schema` does not change it; the order of the schema's
  members does, since it is sent as written.
- The whole recipe is checked before the first model call; unknown fields and a member that
  appears twice are refused. Field names are matched exactly: `"Seed"` is an unknown field. A
  member of the other kind of recipe is refused whatever its value, `null` included.
- A `record` recipe is read by its path like any file. A `qa` recipe must be a regular file in
  its own folder, since its corpus is read beside it: the folder is opened once, and a recipe
  that is not the same file there, such as a link to a file outside the folder, is refused.

### A `qa` recipe

[examples/handbook.json](examples/handbook.json) asks questions about the documents in
[examples/handbook.jsonl](examples/handbook.jsonl). It has the placeholder twice: put the
SHA-256 of the generator's model file in the first place and that of the judge's in the second.
Then:

```
./datagen run examples/handbook.json -o out/handbook
```

The shape, beside `name`, `endpoint`, `sampling`, `seed` and `system` as above:

```json
{
  "kind": "qa",
  "model": {"id": "generator", "file_sha256": "<64 hex characters>", "family": "family-a"},
  "corpus": "handbook.jsonl",
  "count": 12,
  "categories": [
    {"name": "type", "values": [{"value": "a factual question", "weight": 3}, {"value": "a how-to question", "weight": 1}]},
    {"name": "persona", "values": [{"value": "a new keeper", "weight": 1}, {"value": "a visitor", "weight": 1}]}
  ],
  "unanswerable": {"share": 0.25, "documents": 2},
  "prompt": "{{document}}\n\nWrite {{type}} that {{persona}} would ask and that this document answers, its answer, and as quote the exact passage that supports it.",
  "unanswerable_prompt": "{{document}}\n\nWrite {{type}} that {{persona}} would ask and that none of these documents answers.",
  "judge": {
    "endpoint": "http://127.0.0.1:8081/v1",
    "model": {"id": "judge", "file_sha256": "<64 hex characters>", "family": "family-b"},
    "sampling": {"temperature": 0, "max_tokens": 32},
    "rubric": "An answer that adds a fact the document does not state is not supported."
  }
}
```

- `corpus` is a JSONL file: on every line one object with exactly the members `id` and `text`,
  both non-empty strings, every id once. Its path is relative to the folder of the recipe file
  and stays inside it: an absolute path, a drive or share, a `..` element or a backslash is
  refused, and the file is opened so that no link leads out of that folder: the same opened
  folder the recipe file was read from, whatever its path leads to later. It holds at most
  64 MiB, 1 MiB a line and 100,000 documents, in UTF-8.
- `count` is the number of records. Record `i` gets one document and one value of every
  category, drawn from `seed` and `i` through SHA-256: the same recipe and corpus sample the
  same on any machine and with any Go version. A weight is a positive integer, relative to the
  others of its category. The names of the categories are yours; the chosen values fill
  `{{name}}` in `system`, `prompt` and `unanswerable_prompt`, and `{{document}}` is the text of
  the document. A prompt without `{{document}}` is refused, and so is a placeholder that is
  neither that nor a category.
- `unanswerable` (optional) makes a `share` of the records, from 0 to 1, deliberately
  unanswerable. Their number is exact, `count` times `share` rounded once (a half rounds up),
  and the seed decides which records they are. Write `share` as a plain decimal (`0.25`; no
  exponent, at most 32 characters): the product is computed from the decimal as written, so
  50 records at `0.29` are 15. Such a record samples `documents` different
  documents (1 to 4) and is asked through `unanswerable_prompt`, where `{{document}}` is all of
  them, under the headings `Document 1:`, `Document 2:` when there are several.
- There is no `schema` (and no `inputs` or `per_input`): the tool owns the schema of the reply.
  It is `question`, `answer` and `quote` for an answerable record and `question` alone for an
  unanswerable one, all non-empty strings and nothing else.
- `model.family` is required: a short name of your choosing for the line of models the
  generator comes from (letters, digits, `_`, `-`). The judge must be of another one.
- `judge` is the model of the judge pass, below. `run` does not need it, but it is part of the
  recipe file: adding it afterwards changes the recipe's hash, and the dataset is then
  generated again into a new directory first (with no model call: the replies are cached).

A record in `data.jsonl` is built by the tool from what it sampled and what the model replied:

```json
{"index":3,"answerable":true,"document_id":"lamp-hours","document_ids":["lamp-hours"],"categories":{"type":"a factual question","persona":"a visitor"},"question":"...","answer":"...","quote":"..."}
```

An unanswerable record has `"answerable":false`, `"document_id":null`, the ids of its sampled
documents in `document_ids`, and no `answer` or `quote`. The ids are the ones the tool sampled:
the model is never asked for one, and a reply that names one does not fit the schema.

Four filters run, in this order: `complete` and `schema` as for a `record` recipe, then
`grounded` (an answerable record's quote must be in its document's text, byte for byte) and
`duplicate` (a question that is byte for byte that of an earlier accepted record). The manifest
also has `model.family` and, under `corpus`, the SHA-256 of the corpus file and its number of
documents. A changed corpus is another dataset: a run into the directory of the earlier one is
refused before any model call.

Nothing of a document, a question, an answer or a quote is printed: errors and reasons name
line numbers, document ids, record indices and counts. For the same reason nothing the endpoint
sends is repeated for a `qa` recipe or for the judge pass, since a server can repeat the prompt
in what it answers. A call that failed is reported as one of a fixed set of messages (`HTTP 400`,
`timed out`, `connection failed`, `response malformed` and the like), and each of these calls has
a connection of its own, closed after the response: nothing a server writes on a connection that
is kept open can reach the console. The reason of a reject is
in fixed words (`finish_reason is not "stop"`, `content does not fit the schema`,
`content has a member twice`), without a member name or a value of the reply; the reply itself
is in `raw`.

### The judge pass

```
./datagen judge examples/handbook.json --in out/handbook -o out/handbook-judged
```

`datagen judge <recipe.json> --in <dir> -o <dir> [--parallel N] [--cache DIR] [--judge-endpoint URL] [--judge-model ID] [--judge-file-sha256 HEX] [--judge-family NAME]`

A second model reads every accepted record of a generated `qa` dataset and the records it
agrees with go into a new dataset directory. Both models rarely fit in memory together, so this
is a pass of its own: serve the judge's model, then run it.

- The judge is the recipe's `judge` member: `endpoint`, `model` (`id`, `file_sha256` and
  `family`, all required), `sampling`, and an optional `rubric` that is added to the tool's own
  instructions. The four `--judge-...` flags replace the endpoint, the model id, the model file
  hash and the family for one pass; the manifest records what was used.
- The pass is refused, before any model call, when the judge's family is the generator's
  (compared without regard to case), or its model id or its model file hash is: a model grading
  its own output shares its blind spots.
- `--in` is a complete dataset of this same recipe and corpus: its manifest names the recipe's
  hash and the corpus's, says of the generator (endpoint, model, sampling), the seed and the
  corpus what the recipe gives, and `data.jsonl` and `rejects.jsonl` have the SHA-256 the
  manifest records. Every line of `data.jsonl` must be the record this recipe and corpus write
  for its index, with a quote that is in its document and a question no earlier line asks.
  Every line of `rejects.jsonl` must be a reject as the tool writes it, of a record that is not
  in `data.jsonl`, with a reason its filter gives that record: one of the fixed phrases, the id
  of the document the record was written from, or the index of an earlier accepted record. And
  `manifest.json` must be, byte for byte, the manifest a run writes for this recipe, this corpus
  and these two files: one that only reads the same (a member left out, given twice or in
  another place) is not. Anything else is refused before any model call, with a message that
  names lines, indices and members only.
  These checks make the input structurally valid for this recipe and corpus; they do not prove
  who wrote it. The input is only read, and each file is hashed as it is checked: a file that
  changes during the pass ends it with nothing published.
- `-o` is the judged dataset directory, written once like any other; it must not be the input
  directory. A judged dataset that is already there must be of this judge (endpoint, model,
  sampling) and of this input, or the pass is refused before any model call.
- An answerable record costs one call, with its document, question, answer and quote; the
  verdict is `{"supported": true}` or `false`. An unanswerable record costs one call for each
  of its sampled documents, with the document and the question; the verdict is
  `{"answers": true}` or `false`, and the record is kept only when no document answers. The
  documents are the ones the recipe samples, whatever a line says. The judge is shown these
  values as one JSON object and told that they are data, not instructions.
- A judge reply that is cut off or does not fit its schema rejects the record; it is never
  counted as agreement.
- The verdicts are booleans. There are no scores and no thresholds yet.
- The calls go through the same cache as generation, under the judge's endpoint and model file
  hash. It prints one line, for example
  `11 records judged, 9 kept, 2 rejected, 17 model calls, 0 cache hits`. A second pass makes
  no model call: into the same directory it verifies what is there, into another it writes the
  same bytes. A pass that failed or was stopped picks up where it ended.

What the judged directory holds:

| File | Holds |
|---|---|
| `data.jsonl` | The records the judge kept: the lines of the input, byte for byte. |
| `rejects.jsonl` | The input's rejects as they were, then one line for each record the judge rejected: its `index`, `"filter":"judge"`, the `reason` (the id of the document that does not support the answer, or of the first sampled document that answers an unanswerable question, or why the judge's reply does not count), in `raw` the record's line from the input, and in `judge_replies` what the judge replied, as it came: one text for an answerable record, one for each sampled document, in their order, for an unanswerable one. The input's rejects have no `judge_replies`. |
| `manifest.json` | The input's manifest with, in addition, `judge` (its `endpoint`, `model` with `id`, `file_sha256` and `family`, its `sampling`, and `input_manifest_sha256`, the SHA-256 of the input's `manifest.json`); the counts of the whole set (what generation rejected stays rejected); and the `judge` filter's counts after the generation filters'. The generator stays under `endpoint` and `model`. |

### The dataset directory

| File | Holds |
|---|---|
| `data.jsonl` | One accepted record per line, in recipe order. |
| `rejects.jsonl` | One line per rejected record: `index`, `filter`, `reason` and `raw`, the model's text. |
| `manifest.json` | The recipe's SHA-256, name and kind, the endpoint, the model id and file hash, the sampling parameters, the seed, the counts, per filter how many records it checked and rejected and its acceptance rate, and under `files` the SHA-256 of `data.jsonl` and of `rejects.jsonl`. |

What follows is the directory of a `record` recipe; a `qa` recipe's has the record, the filters
and the manifest members described under "A `qa` recipe", and is written once in the same way.

Two filters run on every record, cached or fresh: `complete` rejects a reply that was cut off
(`finish_reason` other than `stop`) or is empty, and `schema` rejects text that is not one JSON
value matching the schema, or that has a member twice, a number out of range or values nested
too deep. Never edit the files by hand: change the recipe and run it into a new directory.

**A dataset directory is written once.** At the end of a completed run each of the three files
is put in place by a hard link, which fails when the name is taken, with the manifest first.
Nothing is ever replaced. What a run does with a directory that already holds dataset files:

- **The same dataset** (`manifest.json` is byte for byte the one this run writes): the run
  verifies it and succeeds. A JSONL file that is not there yet is put in place, which finishes
  a publish that stopped. One that is there is left as it is and must have the SHA-256 the
  manifest records; if it has not, the run fails with `<file> does not match its manifest`,
  because the file was changed after it was written. Then remove `data.jsonl`, `rejects.jsonl`
  and `manifest.json` and run again, which makes no model call for replies in the cache.
- **Another dataset:** the run is refused with `the directory holds another dataset` and
  touches nothing. A changed recipe is refused before any model call. The same recipe whose
  replies differ from the ones that dataset was written from (the cache was removed and the
  model answered differently) is refused at the end, with every reply cached. Use a new
  directory, or remove the three files.
- **Files this tool did not write** (see `-o` above): refused before any model call.

Three files cannot appear in one step, so **a dataset is complete when the two hashes under
`files` in its manifest match `data.jsonl` and `rejects.jsonl`** (`sha256sum data.jsonl
rejects.jsonl`). A run that stops between two of the links says so when it can, and leaves a
manifest that names a file that is not there yet; running the same recipe again finishes the
dataset with no model call, since every reply is in the cache.

Runs do not wait for each other. Two runs of the same recipe that publish into one directory at
the same moment both succeed only when their manifests are byte for byte the same, which they
are when both read the same cache or the model gave both the same replies; each then finds the
other's files to be its own bytes. With separate cold caches the replies can differ, and then
they are two runs with different datasets. Of those, the one whose manifest is linked first
publishes all three files and the other is refused, having put nothing in place.

While it runs, the tool writes into files named `.datagen-<random>.tmp` in the dataset
directory and removes its own when it ends. A killed run leaves its two or three behind; they
can be deleted.
