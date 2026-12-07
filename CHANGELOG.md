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

[Unreleased]: https://github.com/cristiangirlea/datagen/commits/main
