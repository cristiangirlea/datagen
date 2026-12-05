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

[PLAN.md](PLAN.md) is the work queue: built so far is the runner for `record` recipes
(structured records against a schema); question/answer and agent-task recipes come next.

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
  appears twice are refused. Field names are matched exactly: `"Seed"` is an unknown field.

### The dataset directory

| File | Holds |
|---|---|
| `data.jsonl` | One accepted record per line, in recipe order. |
| `rejects.jsonl` | One line per rejected record: `index`, `filter`, `reason` and `raw`, the model's text. |
| `manifest.json` | The recipe's SHA-256, name and kind, the endpoint, the model id and file hash, the sampling parameters, the seed, the counts, per filter how many records it checked and rejected and its acceptance rate, and under `files` the SHA-256 of `data.jsonl` and of `rejects.jsonl`. |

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
