# datagen

Synthetic data for evals and test fixtures, generated with a local model: question/answer sets
for retrieval evals, agent tasks for [hrn-evals](https://github.com/cristiangirlea/hrn-evals),
and structured records (invoices, job postings) for application tests.

It calls a model through any OpenAI-compatible endpoint (served locally by
[inference](https://github.com/cristiangirlea/inference)). Every model call is cached by content
hash, so runs are restartable and reproducible. A `qa` recipe can also name a
[php-python-ai-bridge](https://github.com/cristiangirlea/php-python-ai-bridge), which scores each
accepted record: a rerank score of its answer against its document and the similarity of its
question to the earlier ones (see "The bridge signals"). Redaction through the bridge is planned
for the later filters (see [PLAN.md](PLAN.md)).

[PLAN.md](PLAN.md) is the work queue. Built so far: the runner for `record` recipes (structured
records against a schema) and for `qa` recipes (questions and answers over a corpus of
documents), the bridge signals recorded for `qa` records, the judge pass, in which a second
model checks a `qa` dataset, `datagen calibrate`, which measures the filters against labels,
`datagen corpus`, which builds a corpus from Markdown, `datagen diff`, which verifies two
datasets and counts what changed between them, and `datagen nightly`, a local wrapper that runs a
recipe for a given date and compares it with the night before. A `task` recipe generates coding
scenarios with fixed acceptance criteria and test commands. QA recipes can generate
follow-up questions. Automatic redaction through the bridge is still planned.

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
- A `record` or `task` recipe is read by its path like any file. A `qa` recipe must be a regular file in
  its own folder, since its corpus is read beside it: the folder is opened once, and a recipe
  that is not the same file there, such as a link to a file outside the folder, is refused.

### Job postings

The [posting recipe](examples/postings.json) requests two postings each for a welder,
a pastry chef and a payroll clerk. It asks for short descriptions that mention the three
listed skills so a matcher can work from the text alone. The pay figures are invented
annual amounts without a currency.

Before using a batch, check that each title has the requested employer and city, each
salary range increases and the descriptions actually mention the skills. Check the counts
and run redaction before committing fixtures. The schema limits individual fields but
cannot enforce those relationships or guarantee that free text contains no contact details.

### Invoice inputs

[invoices.json](examples/invoices.json) requests twelve synthetic orders, six each for
`RO-RON` and `GB-GBP`. Copy the recipe, set the model file hash and endpoint, then run
`datagen run invoices.json -o out/invoices --parallel 4`.

Each record contains a `market` and two to four `lines`. A line has a catalog `description`,
an integer `quantity` from 1 to 50 and a net `unit_price` written as a decimal string.
Keep repeated products on separate lines. The schema limits the market to the two listed
combinations. Check the actual counts before using the data, since a reply may choose
the other market or be rejected.

The application supplies synthetic parties, identifiers, dates and tax settings. It computes
amounts and validates the resulting invoices. A schema pass alone makes no claim about
tax compliance or acceptance by a filing service.

### A `task` recipe

The [booking example](examples/docks.json) asks for four independent changes to the same
loading-dock scheduler. Copy the recipe, supply your generator's endpoint, model ID and file
hash, then run `datagen run docks.json -o out/docks`. The scheduler and hidden tests belong
in the consuming eval repository.

Each entry in `tasks` supplies a unique `id` (1–64 letters, digits, underscores or hyphens),
a `requirement` and a nonempty `gate` array of literal commands. Give 1 to 100,000 entries.
Entry `i` gets one request with seed `seed + i`, starting at zero. Use `{{requirement}}`
in `prompt` or `system`. This is the only placeholder. The ID and commands stay out of the
request. Omit `inputs`, `per_input`, `schema` and all QA-specific fields.

The model supplies only `{"scenario":"..."}`. After `complete` and `schema` check the reply
(one string of 1–1,024 characters, no extra fields), `scenario` rejects whitespace-only
strings, embedded NULs and a leading `Purpose:` header, which Harness would interpret as
metadata. Task recipes must use valid UTF-8 and paired JSON surrogate escapes so decoding
cannot silently change the commands. An accepted `data.jsonl` line contains `id`, `prompt` and `gate`.
The prompt joins the trimmed scenario and the unchanged requirement with a blank line.
The recipe supplies the ID and commands even when the scenario contains template syntax.
Rejected entries stay in `rejects.jsonl` with their original zero-based index.

Datagen never executes the commands. Review each scenario against its requirement, verify
the gates against trusted tests and check fixtures with the bridge's `redact` before committing.
The consuming suite adds its own agent matrix, hidden files and worktree checks. A dataset
with rejections is incomplete for a suite that needs every task.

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
  "prompt": "{{document}}\n\nWrite {{type}} that {{persona}} would ask and that this document answers. Ask for one thing only, never two questions in one. Give the answer; it must answer the whole question directly. As quote, copy the exact passage that supports it.",
  "unanswerable_prompt": "{{document}}\n\nWrite {{type}} that {{persona}} would ask and that none of these documents answers.",
  "judge": {
    "endpoint": "http://127.0.0.1:8081/v1",
    "model": {"id": "judge", "file_sha256": "<64 hex characters>", "family": "family-b"},
    "sampling": {"temperature": 0, "max_tokens": 400},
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
  neither that nor a category. Tell the model to ask for one thing only: without that it
  sometimes joins two questions and may answer only one of them.
- `unanswerable` (optional) makes a `share` of the records, from 0 to 1, deliberately
  unanswerable. Their number is exact, `count` times `share` rounded once (a half rounds up),
  and the seed decides which records they are. Write `share` as a plain decimal (`0.25`; no
  exponent, at most 32 characters): the product is computed from the decimal as written, so
  50 records at `0.29` are 15. Such a record samples `documents` different
  documents (1 to 4) and is asked through `unanswerable_prompt`, where `{{document}}` is all of
  them, under the headings `Document 1:`, `Document 2:` when there are several.
- There is no `schema` (and no `inputs` or `per_input`): the tool owns the schema of the reply.
  For the final turn it is `question`, `answer` and `quote` for an answerable record and `question` alone for an
  unanswerable one, all non-empty strings and nothing else.
- `model.family` is required: a short name of your choosing for the line of models the
  generator comes from (letters, digits, `_`, `-`). The judge must be of another one.
- `judge` is the model of the judge pass, below. `run` does not need it, but it is part of the
  recipe file: adding it afterwards changes the recipe's hash, and the dataset is then
  generated again into a new directory first (with no model call: the replies are cached).
- `bridge` (optional) is `{"endpoint": "http://127.0.0.1:8090/v1"}`: the bridge that scores the
  accepted records, below. It is written like the model's `endpoint` (the API base path, no
  credentials, `?` or `#`; jobs go to `<endpoint>/jobs`) and holds nothing else: the service
  token is never in a recipe. A `bridge` member in a `record` recipe is refused, `null` included.
  It changes the recipe's hash: the same recipe with it is another dataset.

A record in `data.jsonl` is built by the tool from what it sampled and what the model replied
(the `quote` as the document has it, see the filters below):

```json
{"index":3,"answerable":true,"document_id":"lamp-hours","document_ids":["lamp-hours"],"categories":{"type":"a factual question","persona":"a visitor"},"question":"...","answer":"...","quote":"..."}
```

An unanswerable record has `"answerable":false`, `"document_id":null`, the ids of its sampled
documents in `document_ids`, and no top-level `answer` or `quote`. The ids are the ones the tool sampled:
the model is never asked for one, and a reply that names one does not fit the schema.

Four filters run, in this order: `complete` and `schema` as for a `record` recipe, then
`grounded` (every quote must be a passage of the first sampled document) and
`duplicate` (a repeated question in the same conversation or an exact repeat of an earlier
accepted question in the same context).

`complete` also rejects a reply with an unfinished answer, in the history or the final one: an
answer that ends with a colon, or inside a fenced code block that it does not close. A model
sometimes writes "Run the following command:" and leaves the command in the quote, with a normal
`finish_reason`. An answer that is whole and ends with a colon is rejected too.

A quote is a passage of the document when it is in the text byte for byte. A model seldom copies
that exactly, so a quote also counts when it reads the same as a passage under four
equalities and no other: every run of white space is one space, and white space around the
quote is dropped; the dashes U+2010 to U+2015 and the minus sign U+2212 are `-`; the marks
U+2018, U+2019, U+201A, U+201B and U+2032 are `'`, and U+201C, U+201D, U+201E, U+201F and
U+2033 are `"`; and Markdown marks count for nothing, on either side: a run of backticks, an
asterisk, and the brackets and target of a link `[text](target)` on one line whose target has no
white space or brackets and pairs its parentheses. A code fence's info string is a word like any
other: a quote that adds or leaves out the `sh` of a fence is another text. Every word must
still be there, in the same order; the first and the last may be part of a longer word of the
document, as in a byte-for-byte match. Capitals, `…` for three dots, underscores, list markers and
table bars are differences, and a quote that is only white space or marks matches nothing unless
the text has it as it is. The `quote` written
to `data.jsonl` is then the first such passage in the document's own bytes, not the model's
spelling of it (the reply as the model wrote it stays in the cache), so the quote of every
record in `data.jsonl` is in its document byte for byte. The reject reasons, the manifest and
the cache keys are the same as under a byte-for-byte check.

#### Follow-up questions

To try two turns, use [followups.json](examples/followups.json) beside
[handbook.jsonl](examples/handbook.jsonl). Set the model details as for a single turn
and run the recipe into a new dataset directory. The optional
`turns` value is an integer from 1 to 4, including the final question. Omitting it or setting
it to 1 keeps the original prompts, reply schemas and record format.

One generation call writes one conversation. `count` counts conversations. For two or more
turns, `history` holds exactly `turns - 1` exchanges in order, before the final question.
For example, the following fields describe a two-turn conversation.

```json
{
  "history": [
    {"question": "When can visitors come?", "answer": "On Saturdays between ten and four.", "quote": "Visitors are welcome on Saturdays between ten and four."}
  ],
  "question": "How many of them can climb at once?",
  "answer": "At most six.",
  "quote": "No more than six may climb the tower at a time"
}
```

The recipe prompt and `unanswerable.share` apply to the final question. Even when that
question has no answer, every history answer needs a supporting quote from `document_ids[0]`.
Datagen checks quote membership and saves the document's exact spelling. The separate judge
checks support and whether the question follows from the earlier conversation.

For exact duplicate checks and bridge embeddings, a multi-turn query is a JSON array of
strings alternating earlier questions and answers, ending with the final question. Quotes
and the final answer are excluded. The same follow-up can therefore occur in different
contexts. The bridge's text limit applies to this whole query. Reranking still uses only
the final answer, when present.

The manifest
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

### Building a corpus from Markdown

```
./datagen corpus -o out/docs.jsonl docs README.md
```

`datagen corpus -o <corpus.jsonl> [--max-chars N] <file.md | dir>...`

writes a corpus file for a `qa` recipe from Markdown, every document at most `--max-chars`
characters (default and highest 8192, the bridge's limit on a text, so every document is scored
whole).

- Paths are relative to the current folder and stay inside it: an absolute path, a drive or share
  and a `..` that leads out are refused, and no link is followed out of the folder. A directory
  gives every regular `*.md` file under it, in name order; files are taken in the order given.
- A file is cut into sections before every heading (`#` to `######`) outside a fenced code block;
  text before the first heading is a section too. Blank sections and sections that hold only their
  heading are left out. A section longer than the limit is cut at blank lines, a paragraph still
  too long at line ends, and a line still too long every `--max-chars` characters; the pieces are
  packed in order into as few documents as fit.
- The id of a document is its file's path with forward slashes, `#` and its number in that file
  from 1: `docs/setup.md#3`. A file given twice is refused, since its ids would repeat.
- Files must be UTF-8; a byte order mark is dropped and CRLF line ends are read as LF.
- The output is written once: an existing file is refused and left as it is, its folder must
  exist, and a build that fails or is interrupted (Ctrl+C once) leaves no file; a second Ctrl+C
  ends the process at once and can leave a `.datagen-*.tmp` file beside the output. The same inputs give the same
  bytes. It prints `corpus: N documents from M files; the longest has K characters`.

### The bridge signals

With a `bridge` member, `datagen run` asks the bridge (protocol v1, `POST /v1/jobs` and polling
`GET /v1/jobs/{id}`) for two numbers about each record the filters accepted, and writes them
into its line in `data.jsonl`, after the members above:

```json
{"index":6,"answerable":true,...,"quote":"...","rerank_score":0.8125,"nearest_similarity":0.7216878364870323,"nearest_index":3}
```

- `rerank_score` is the `rerank` task's score of the record's answer, as the query, against its
  document, the one candidate. Answerable records only. The number is the bridge's, as it
  sent it.
- `nearest_similarity` and `nearest_index`: the highest similarity of the record's question to
  the question of an earlier accepted record, and that record's `index` (the earliest on a tie).
  The first accepted record has neither. Every question is compared with every earlier one, so
  this takes time quadratic in the accepted records (and holds their vectors in memory): minutes
  at the 100,000 records a recipe may have. The similarity is the dot product of the two unit
  vectors the `embed` task returned for the questions, computed here with every product rounded
  on its own, so it is the same on every machine; the vectors are not written.
- **Neither score rejects records.** The [P2 measurements](PLAN.md) support keeping the scores
  for inspection. Signals are computed over the accepted
  records only, in record order, after the four filters, and do not depend on the order the
  bridge's answers arrive in. Without the member a recipe writes the same bytes as before the
  bridge existed, for `record` and for `qa`.
- **The token** is the environment variable `DATAGEN_BRIDGE_TOKEN`, and nowhere else: not in a
  recipe, a flag, a manifest, a cache entry, an error or the console. A missing or empty one
  (or one that is not printable ASCII without spaces, or of fewer than 32 characters, which is
  what the bridge itself requires of its tokens) is refused before any model or bridge call. It is sent as `Authorization: Bearer ...` to the bridge's endpoint only: redirects are
  refused, proxy variables are ignored, and no response is read past 8 MiB. The endpoint is the
  recipe's, so run only a recipe whose `bridge` endpoint you trust with the token. Plain `http`
  is accepted only for this machine (`localhost` or a loopback address); any other host needs
  `https`. For plain `http` the address that is dialled is checked too, and only a loopback one
  is connected to: a `localhost` that resolves to another machine is refused before a byte is
  sent. The bridge's own text is never shown, and neither is anything it repeats of what it was
  sent: an error code is shown only when it is one of protocol v1's and does not hold the token,
  and any other as `an unknown error code`.
- **Limits** of the bridge are checked before the first job: a text of more than 8192 characters
  (a document, an answer or a question), an answer or a question that is only whitespace (the
  bridge refuses such a text with HTTP 400), a request of more
  than 262144 bytes. The run stops with the limit and the document id or record index, never
  the text. A document that an answerable record samples is checked before the first model
  call; an answer or a question only once the replies are in, since they are the model's, and
  before the first job. Questions go in jobs of at most 32 texts, 200000 characters and 262144
  bytes, in record order, and an answer goes with its document in one `rerank` job. At most
  four jobs are in flight at the bridge, whatever `--parallel` is, which is for the model's
  slots.
- **The cache** holds every bridge result, under a key of the bridge endpoint, the task and the
  exact input (never the token), beside the model's replies. A second run makes no bridge call
  and writes the same bytes. A result is checked before it is stored, and what is stored is
  only what was checked, written by this tool (never the bridge's own JSON, so a member it adds
  is not kept): `rerank` must rank exactly the documents sent, each once, with finite scores;
  `embed` must give one vector for each text, of the 384 dimensions protocol v1 fixes (stated by
  the result, and the length of every vector) and each of unit length, within what rounding to
  six decimals allows. A model name is letters, digits and `. _ : / @ + -` (at most 128; the
  manifest reader and the judge hold a manifest to the same rule, and an empty name is a task
  that was not needed). What is to be stored is searched for the token, and a result that holds
  it, in a model name or in the digits of a vector, is refused. A result that fails is an error naming the task and is not
  stored, so a repaired bridge is asked again with the same cache; one that fails in the cache
  is an error too, and is not asked for again in silence: remove that cache entry. The model
  name the bridge reports must be the same in every result of a task, cached or fresh; if it
  changed, the run stops saying so, and needs a new cache directory and a bridge that serves
  one model.
- **When the bridge fails** the run stops with an error that names the task and the status or
  the bridge's error code (`bridge rerank: HTTP 429 (capacity_exceeded) after 3 retries`,
  `bridge embed: job failed (task_failed)`, `bridge rerank: job timed_out
  (deadline_exceeded)`, `bridge rerank: no result within 3m0s (status running); cancel was
  requested`, `bridge embed: connection failed`) and never the bridge's free-text message nor
  any text of a record. Nothing is published. A busy (429) or draining (503) bridge is waited
  for as long as its `Retry-After` says, up to three times; a delay that is longer than the
  time left for the job ends the wait at once with that status, and a deadline that passes
  while waiting names the last HTTP status, which is taken when the headers arrive, so an answer
  whose body stalls or is cut off or too large still reports it. A submission that was written
  and not answered is said to have an outcome that is unknown, not to be unsubmitted. A job
  is waited for at most three minutes. It is cancelled, as far as a request can do that, when
  that time passes, when the run is interrupted and when a poll fails: the error that stopped
  the run is the one reported, whatever the cancel took, and it says `cancel was requested`
  only when the request was written, and `a cancel was attempted` otherwise. The next run finishes with the model's replies and the bridge
  results that are cached, and asks for the rest.
- The manifest has, beside `corpus`, `bridge` with the `endpoint` and the `rerank_model` and
  `embed_model` names the bridge reported. A name is empty when its task was not needed: no
  accepted answerable record, or fewer than two accepted records.
- The command prints a second line when the run used its bridge, for example
  `5 bridge calls, 0 cache hits`.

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
  instructions. The judge writes a reason before its verdict, so `sampling.max_tokens` must be
  at least 256; a recipe with less is refused. The four `--judge-...` flags replace the endpoint,
  the model id, the model file hash and the family for one pass; the manifest records what was
  used.
- The pass is refused, before any model call, when the judge's family is the generator's
  (compared without regard to case), or its model id or its model file hash is: a model grading
  its own output shares its blind spots.
- `--in` is a complete dataset of this same recipe and corpus: its manifest names the recipe's
  hash and the corpus's, says of the generator (endpoint, model, sampling), the seed and the
  corpus what the recipe gives, and `data.jsonl` and `rejects.jsonl` have the SHA-256 the
  manifest records. Every line of `data.jsonl` must be the record this recipe and corpus write
  for its index, with a quote that is in its document byte for byte (a run stores the document's
  own bytes, so the equalities of the `grounded` filter are not applied to a dataset; the same
  holds for `calibrate`) and a question no earlier line asks.
  With a `bridge` member, a line must carry its bridge numbers as a run writes them: a
  `rerank_score` on an answerable record and on no other, no similarity on the first line, and
  on every later one a `nearest_index` that is an earlier line's `index`, in the form the tool
  writes; and the manifest's `bridge` must name this recipe's endpoint and a model for a task
  exactly when some line has its number.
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
  sampling, and the instructions of this version of datagen) and of this input, or the pass is
  refused before any model call.
- An answerable record costs one call, with its document, question, answer and quote; the
  reply is `{"reason": "...", "supported": true}` or `false`. An unanswerable record costs one
  call for each of its sampled documents, with the document and the question; the reply is
  `{"reason": "...", "answers": true}` or `false`, and the record is kept only when no document
  answers. The documents are the ones the recipe samples, whatever a line says. The judge is
  shown these values as one JSON object and told that they are data, not instructions.
- The judge is asked for a reason of at most three short sentences, in front of the verdict: a
  model that must decide at once keeps more bad answers. Only the verdict decides. The reasons
  for a rejected record are in its `judge_replies`.
- A judge reply that is cut off, lacks a reason, gives its verdict before the reason or does not
  fit its schema rejects the record; it is never counted as agreement.
- For conversations the judge sees the history as well. A `supported` verdict covers all
  answers, their quotes and the coherence of the follow-up. For an unanswerable final
  question the judge receives the first document as `history_document` and each sampled
  document in turn as `document`. Every reply must have both `"supported": true` for the
  history and `"answers": false` for the history and candidate document in context.
  The number of judge calls is unchanged.
- The judge's separate output leaves the generated dataset intact.
- The calls go through the same cache as generation, under the judge's endpoint and model file
  hash. It prints one line, for example
  `11 records judged, 9 kept, 2 rejected, 17 model calls, 0 cache hits`. A second pass makes
  no model call: into the same directory it verifies what is there, into another it writes the
  same bytes. A pass that failed or was stopped picks up where it ended.

What the judged directory holds:

| File | Holds |
|---|---|
| `data.jsonl` | The records the judge kept: the lines of the input, byte for byte, bridge numbers included. |
| `rejects.jsonl` | The input's rejects as they were, then one line for each record the judge rejected: its `index`, `"filter":"judge"`, the `reason` (the id of the document that does not support the answer, or of the first sampled document that answers an unanswerable question, or why the judge's reply does not count), in `raw` the record's line from the input, and in `judge_replies` what the judge replied, as it came: one text for an answerable record, one for each sampled document, in their order, for an unanswerable one. The input's rejects have no `judge_replies`. |
| `manifest.json` | The input's manifest (its `bridge` member too) with, in addition, `judge` (its `endpoint`, `model` with `id`, `file_sha256` and `family`, its `sampling`, `instructions_sha256`, the SHA-256 of the tool's own instructions and reply schemas, and `input_manifest_sha256`, the SHA-256 of the input's `manifest.json`); the counts of the whole set (what generation rejected stays rejected); and the `judge` filter's counts after the generation filters'. The generator stays under `endpoint` and `model`. |

### Calibration against hand labels

```
./datagen calibrate examples/handbook.json --in out/handbook --labels labels.jsonl --judged out/handbook-judged
```

`datagen calibrate <recipe.json> --in <dir> --labels <file> [--judged <dir>]`

The cut-offs for the bridge's numbers come from records labelled by hand, never from a guess.
This command measures them against the labels: it reads a generated `qa` dataset and a labels
file, and prints, for each filter, what it would reject. It writes nothing and calls no model.
The dataset is checked exactly as the judge pass checks its input (see `--in` under "The judge
pass"): a complete dataset of this recipe and its corpus as they are now, every line the record
a run writes, bridge numbers only where a run with this recipe's `bridge` member writes them, and
the manifest byte for byte the one a run writes for those files.

The labels file is written by hand, one JSON object per line, one line for each record of
`data.jsonl` that was labelled:

```json
{"index": 4, "grounded": true, "duplicate_of": null}
{"index": 9, "grounded": false, "duplicate_of": 4}
```

- `index` is the record's `index`.
- `grounded` is `true` when the source supports every answer in the record. A supported answer
  that covers only part of its question is still grounded; one whose omission changes what it
  says is not. For an unanswerable final question, neither the history nor any sampled document
  may answer it.
- `duplicate_of` is the `index` of an earlier record of the same `data.jsonl` that asks the same
  thing in context, or `null`.

All three members are required and no other is allowed. A line that is not exactly that object,
a record that is not in `data.jsonl`, a record labelled twice, or a `duplicate_of` that is not an
earlier record of `data.jsonl` stops the command with the line's number, never its text, and so
does a line longer than 65,536 bytes. A byte order mark at the start of the file and Windows line
endings are fine.

It prints the labels' counts, then:

- **grounding**: for each `rerank_score` a labelled answerable record carries, taken as the
  cut-off (a record below it is rejected), how many records it rejects, how many of those are
  not grounded (right) and grounded (wrong), how many records that are not grounded it keeps
  (missed), and the precision (right among the rejected) and recall (right among all those not
  grounded). A labelled answerable record without a `rerank_score` is kept at every cut-off, so
  when it is not grounded it is missed at every one; the line above the table says how many there
  are.
- **dedup**: the same for `nearest_similarity` (a record at or above the cut-off is rejected),
  against the records with a `duplicate_of`.
- **judge**, with `--judged`: the same once, for the records the judge rejected, against the
  records that are not grounded. The judged directory must be the judge pass's output for this
  very input, as the judge writes it: its files have the SHA-256 its manifest records; its
  `data.jsonl` is the input's lines it keeps, in the input's order; its `rejects.jsonl` is the
  input's rejects first, line for line, then the judge's reject of every record of the input it
  does not keep, in record order, each holding that record's line from the input in `raw`, the
  judge's replies (one for an answerable record, one for each of its documents for an
  unanswerable one, each no longer than the content of one model response can be; documents of
  the same text are one request, so one reply) and the reason the judge gives for those replies,
  a reply cut off or not; and its manifest is, byte for byte, the input's with the judge (the
  recipe's, only its endpoint and model set from outside, as `datagen judge` allows), the input's
  manifest by its SHA-256, the counts of its files, and the judge's filter line after the
  input's. A dataset judged by a version of datagen with other judge instructions is refused:
  judge the input again into a new directory. An interrupt ends a calibration at once: it writes no file.

A `-` is a share with nothing to share: no record rejected, or none bad. The labels are only of
records generation accepted, so what the generation filters already rejected is not in these
numbers. A dataset written without a `bridge` member has no numbers to try. The tool chooses no
cut-off. [PLAN.md](PLAN.md) records the measurements and why both cut-offs remain disabled.

### Comparing two datasets

```
./datagen diff out/monday out/tuesday -o tuesday-diff.json
```

`datagen diff <old-dir> <new-dir> [-o <report.json>]`

verifies two dataset directories and reports, as JSON, how the second differs from the first. It
needs no recipe, corpus, cache or model, and writes to neither directory. Both must hold the same
kind of recipe's data; a generated dataset can be compared with its judged one.

```json
{
  "format": 1,
  "kind": "record",
  "identical": false,
  "old": {
    "manifest_sha256": "<64 hex characters>",
    "recipe_sha256": "<64 hex characters>",
    "counts": {
      "records": 6,
      "accepted": 5,
      "rejected": 1
    }
  },
  "new": {
    "manifest_sha256": "<64 hex characters>",
    "recipe_sha256": "<64 hex characters>",
    "counts": {
      "records": 6,
      "accepted": 6,
      "rejected": 0
    }
  },
  "accepted": {
    "added": 1,
    "removed": 0,
    "changed": 2,
    "unchanged": 3
  },
  "recipe_differs": [],
  "provenance_differs": [
    "model.file_sha256"
  ],
  "results_differ": [
    "counts.accepted",
    "counts.rejected",
    "files.data.jsonl.sha256",
    "files.rejects.jsonl.sha256",
    "filters"
  ]
}
```

- `identical` is true when the two manifests are the same bytes. They hold the hashes of both JSONL
  files, so rejects that differ make it false even when no accepted record changed: then
  `results_differ` holds `files.rejects.jsonl.sha256` and not `files.data.jsonl.sha256`.
- `accepted` counts accepted records only. A `task` record is matched by its `id`, any other by its
  index in the recipe (for a `record` dataset, whose lines do not state it, the index is worked out
  from `rejects.jsonl`). A matched record whose line differs in any byte, bridge numbers included,
  is `changed`. When the recipe changed, the same index can be another request: read the counts
  together with `recipe_differs`.
- `recipe_differs`, `provenance_differs` and `results_differ` name the manifest members that differ
  (`recipe.sha256`; `endpoint`, `model.id`, `sampling.temperature`, `seed`, `corpus.sha256`,
  `judge` and so on; for the results those under `counts` and `files`, and `filters`), sorted. A member that only one side has is named alone. Their values are in
  the two manifests. Two datasets judged by versions of datagen with other judge instructions can
  be compared: `judge.instructions_sha256` is then among the names.
- The report has no text or id of a record, no reject reason, no path and no time. The same two
  datasets always give the same bytes.
- **What is refused:** a dataset with a file missing, a file that does not have the SHA-256 its
  manifest records, a manifest that is not byte for byte as this tool writes it, a judged dataset
  from before `instructions_sha256` was recorded (judge its input again), or files that
  contradict the manifest's counts and filters. This shows that a dataset is whole, not who wrote
  it: unlike `judge`, the command has no recipe to hold the records to. The comparison is not
  schema revalidation against the recipe, a semantic quality or privacy check, or release readiness evidence.
- **Exit codes:** 0 when both were compared, whatever the difference; 1 when one was refused or
  the report could not be written; 2 for wrong arguments. On a failure nothing goes to stdout.
- With `-o` the report goes to a file and one line of counts to stdout. The file is written once:
  an existing one is refused and left as it is. Failure before publication leaves no report;
  cleanup failure after publication is reported separately and the committed report remains.
  Its folder must exist, support hard links and be outside both dataset directories and their
  descendants. Do not concurrently rename or replace directory trees during the comparison.
  A shell's
  `> report.json` instead empties an earlier report before the command starts.

### A dated run

`datagen nightly <recipe.json> --root <dir> --date YYYY-MM-DD [--parallel N]`

runs a recipe into `<root>/<recipe name>/<date>/` with a cache of its own and writes `diff.json`
against the latest earlier night. It schedules nothing. It refuses, before any model call, a recipe
with a `bridge` or a `redaction` member and an earlier night that was judged or bridged, or whose
manifest has a `redaction` member or does not list exactly the filters of its kind in order (a
filter named `redact`, for example). Redaction is not supported yet; a `schema` property may still
be called `redaction` or `redact`, as it is only data. [docs/nightly.md](docs/nightly.md) has the steps, the limits and
what is still to be decided before it runs on a schedule.

### The dataset directory

| File | Holds |
|---|---|
| `data.jsonl` | One accepted record per line, in recipe order. |
| `rejects.jsonl` | One line per rejected record: `index`, `filter`, `reason` and `raw`, the model's text. |
| `manifest.json` | The recipe's SHA-256, name and kind, the endpoint, the model id and file hash, the sampling parameters, the seed, the counts, per filter how many records it checked and rejected and its acceptance rate, and under `files` the SHA-256 of `data.jsonl` and of `rejects.jsonl`. A `qa` recipe with a bridge adds `bridge` (see "The bridge signals"). |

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

## Licence

[MIT](LICENSE).
