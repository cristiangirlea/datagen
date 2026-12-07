# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `datagen run <recipe.json> -o <dir>`: generates structured records from a `record` recipe with
  a local model behind an OpenAI-compatible endpoint. Every reply is constrained to the recipe's
  JSON Schema; every model call is cached by content hash, so a second run of the same recipe
  makes no model call and a stopped run finishes where it left off. The output is a dataset
  directory written once: `data.jsonl`, `rejects.jsonl` (each reject with its filter and reason)
  and `manifest.json` (recipe and model hashes, counts and the acceptance rate per filter).
  `--parallel` sets the requests in flight and `--cache` the cache directory.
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

[Unreleased]: https://github.com/cristiangirlea/datagen/commits/main
