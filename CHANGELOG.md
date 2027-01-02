# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `datagen diff <old-dir> <new-dir> [-o <report.json>]` verifies two datasets and reports, as JSON,
  how many accepted records were added, removed or changed, and which manifest members differ.
- `datagen nightly <recipe.json> --root <dir> --date YYYY-MM-DD` runs a recipe into a directory for
  that date and compares it with the latest earlier date that has a manifest. If that dataset is
  damaged, or has another name, kind or seed, the run stops before any model call. It schedules
  nothing.
- [QA conversations](examples/followups.json) support one to four turns with the optional
  `turns` setting. Earlier answers include source quotes. The final question can be
  unanswerable. The separate judge checks whether the follow-up fits the conversation
  and whether the quotes support the answers.
- `datagen run <recipe.json> -o <dir>`: generates structured records from a `record` recipe with
  a local model behind an OpenAI-compatible endpoint. Every reply is constrained to the recipe's
  JSON Schema; every model call is cached by content hash, so a second run of the same recipe
  makes no model call and a stopped run finishes where it left off. The output is a dataset
  directory written once: `data.jsonl`, `rejects.jsonl` (each reject with its filter and reason)
  and `manifest.json` (recipe and model hashes, counts and the acceptance rate per filter).
  `--parallel` sets the requests in flight and `--cache` the cache directory.
- `datagen run` accepts [`task` recipes](examples/docks.json) for coding evaluations.
  The recipe fixes each task's ID, requirements and test commands. The model writes a short
  scenario. Each accepted record contains the ID, prompt and commands. Datagen never runs them.
- The [invoice recipe](examples/invoices.json) generates synthetic order lines for Romanian
  and UK application tests. Unit prices are decimal strings. The application calculates taxes and totals.
- `qa` recipes for `datagen run`: questions and answers over a corpus of documents (a JSONL file
  in the recipe's folder). Documents and weighted categories are sampled from the seed, a stated
  share of the questions is deliberately unanswerable, and each accepted answerable question
  names its document and a supporting quote that is in it word for word. A question whose quote
  is not in its document, or that repeats an earlier question, is a reject with its reason.
- `datagen judge <recipe.json> --in <dir> -o <dir>`: a second pass over a generated `qa`
  dataset by a model from another family. It keeps an answerable question when the judge finds
  its answer supported by its document, and an unanswerable one when no sampled document
  answers it, and writes a new dataset directory whose manifest records both models. The judge
  is set in the recipe's `judge` member or with the `--judge-*` flags.
  The judge writes a short reason before each verdict, kept in `judge_replies` for the records it
  rejects, so `judge.sampling.max_tokens` must be at least 256. The manifest names the judge's
  instructions by their hash (`instructions_sha256`); a dataset judged by an earlier build with
  other instructions is refused, and must be judged again into a new directory.
- Bridge signals on `qa` records: a `qa` recipe with a `bridge` member (the bridge's endpoint)
  records, for each accepted record, the rerank score of its answer against its document and the
  highest similarity of its question to an earlier accepted question, with that question's index.
  The numbers are recorded only; nothing is rejected on them yet. The bridge token is read from
  `DATAGEN_BRIDGE_TOKEN`, is sent only to that endpoint (plain `http` only to this machine) and
  is never written to a dataset or the cache. Bridge results are cached like model calls, and
  `datagen judge` carries the numbers through. Recipes without the member write the same bytes
  as before.
- `datagen calibrate <recipe.json> --in <dir> --labels <file> [--judged <dir>]`: measures the
  filters against hand labels (`labels.jsonl`: `index`, `grounded`, `duplicate_of` per record).
  For every rerank score and every question similarity among the labelled records, used as a
  cut-off, it prints how many records grounding or dedup would reject and the precision and
  recall of those rejections; with `--judged`, the same for the judge's rejections. It chooses
  no threshold, writes no file and calls no model. The dataset is checked as the judge pass
  checks its input, and a judged directory must be exactly what `datagen judge` wrote for it. A
  wrong label stops it with the line number, never the line's text.
- `datagen corpus -o <corpus.jsonl> [--max-chars N] <file.md | dir>...`: builds the corpus a `qa`
  recipe reads from Markdown files, cut at headings into documents no longer than the bridge's
  limit of 8192 characters (a section still too long at blank lines, then lines). Each document's
  id is its file's path and its number in that file; the output is written once and never
  replaces a file.

### Changed

- The [job posting recipe](examples/postings.json) now limits titles, employers and cities
  to the sample values. Each posting lists three skills and has a description of at most
  450 characters. Both salary bounds must be positive.
- The prompt of the [handbook recipe](examples/handbook.json) asks for one thing only and for an
  answer to the whole question, since a model sometimes joins two questions and answers one.
- A `qa` record's quote no longer has to be copied byte for byte: it is accepted when it reads
  the same as a passage of its document with white space, dashes and quotation marks spelled one
  way (line breaks, a curly quotation mark, an en dash) and Markdown marks left out (backticks,
  asterisks, the brackets and target of a link), and `data.jsonl` then stores the document's own
  passage. Every word must still be there in order; case, the info string of a code fence and `…`
  still count as differences, and a dataset is still checked byte for byte by `datagen judge` and
  `datagen calibrate`.
- In a `qa` recipe, the `complete` filter also rejects a reply with an answer that ends with a
  colon or inside a code block it does not close, such as "Run the following command:" with no
  command. Datasets written before are still read by `datagen judge` and `datagen calibrate`.
  Running a recipe again into the directory of one that holds such an answer is refused: use a
  new directory.
- `datagen judge` refuses a `--judge-*` value that is not valid UTF-8, before any model call:
  its manifest could not name that model as given.

### Fixed

- A stopped or failed run, and the cache after a failed write, remove a temporary file only while
  its name still leads to the file the run created: a file put at that name by anything else is
  left as it is.

[Unreleased]: https://github.com/cristiangirlea/datagen/commits/main
