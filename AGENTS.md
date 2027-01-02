# datagen

Synthetic data for evals and test fixtures, generated with a local model: question/answer sets
for retrieval evals, agent tasks for `hrn-evals`, and structured records (invoices, job postings)
for application tests. **Built so far:** `datagen run` for `record`, `task` and `qa` recipes (the cache, the
write-once dataset directory; bridge signals on `qa` records), `datagen judge`, `datagen calibrate` and `datagen corpus` (a corpus
from Markdown in sections under the bridge's limit), `datagen diff` and `datagen nightly` (one dated run; its schedule is not in this repository); `PLAN.md` says what is next.

`PLAN.md` is the work queue and holds every decision with its reason (language, model, storage,
filters, contracts). A session reads it first, takes the first unchecked phase whose
prerequisites are done, delivers it as one PR, and ticks that phase in `PLAN.md` in the same PR.
Don't re-argue a decision recorded there; if new measurements change one, change the table row
and its reason.

| Path | Holds |
|---|---|
| `PLAN.md` | Work queue (phases P0-P4), boundaries, contracts, filters, decisions. |
| `README.md` | What the repository is for, and how to run a recipe, the judge pass and the calibration. |
| `cmd/datagen/` | The command: `datagen run <recipe.json> -o <dir> [--parallel N] [--cache DIR]`, `datagen judge <recipe.json> --in <dir> -o <dir>`, `datagen calibrate <recipe.json> --in <dir> --labels <file> [--judged <dir>]`, `datagen corpus -o <corpus.jsonl> [--max-chars N] <file.md \| dir>...`, `datagen diff <old-dir> <new-dir> [-o <report.json>]` and `datagen nightly <recipe.json> --root <dir> --date YYYY-MM-DD [--parallel N]`. |
| `internal/` | `recipe` (parse, validate, sample), `corpus` (the documents of a `qa` recipe), `sections` (Markdown cut into documents under a character limit), `qa` (its reply schemas, its record and the bridge numbers on it), `schema` (the JSON Schema subset), `model` (the chat call), `bridge` (the bridge's job API: rerank and embed), `cache`, `filter` (the chain; grounded, duplicate, judge), `dataset` (the three files, written once, and read by a later pass), `rootfile` (the checked open and the hard-link probe both use), `runner` (ties them together: `Run`, `Judge`, `Calibrate`, `BuildCorpus`, `Diff`, `Nightly`). |
| `docs/nightly.md` | The steps and limits of a nightly run, and the decisions behind it. |
| `examples/` | Recipes the README refers to, and the corpus of the `qa` one; invented content only. |
| `.github/workflows/ci.yml` | CI on GitHub's runners, Linux and Windows. `.claude/skills/check/` runs the same commands. |
| `scripts/scrub-check.sh` | Fails when a file or commit holds a word of the owner's private list; the owner runs it before publishing or merging. |
| `out/`, `.cache/` | Ignored: generated datasets and the model-call cache. |

## Checks

The full local checks are what CI runs (`/check` runs them), from the repository root:
`gofmt -l .` (must print nothing), `go vet ./...`, `go build ./...`, `go test -count=1 ./...`.
Tests use a fake model server (`net/http/httptest`): no GPU, no network beyond loopback.
`.github/workflows/ci.yml` runs them on Linux and Windows for pull requests and pushes to `main`,
and skips a change that touches only top-level `*.md` or `docs/**.md`. For such a change, and
for `.claude/settings.json`, run `git diff --check origin/main...HEAD` and parse the settings
(`node -e "JSON.parse(...)"`) by hand.

## Repository rules

- **Boundaries.** Model serving lives in `inference`; embedding, reranking and redaction in
  `php-python-ai-bridge` (called over HTTP, not rewritten); the eval engine in `harness`
  (`hrn eval`); eval suites in `hrn-evals`. All four are on GitHub
  (`cristiangirlea/<name>`).
- **Go, standard library only**, one static binary. No new dependency without a reason in
  `PLAN.md`.
- **No real personal data**, ever, not even as a seed. Committed fixtures pass the bridge's
  `redact` filter first.
- **Generated data is regenerated, never edited by hand.** A dataset directory (`data.jsonl`,
  `rejects.jsonl`, `manifest.json`) is the output of a recipe, seed and model; its manifest
  records their hashes and the counts. To fix a record, change the recipe or a filter and rerun
  into a new directory (the cache makes reruns cheap). Hand-edits break reproducibility and the
  manifest. The exception is the hand-labelled calibration set (P0/P2), written by hand on purpose.
- Generated output goes to `out/` (ignored) unless a phase says to commit it. Model files
  (`*.gguf`) are never committed.
- Thresholds (grounding, dedup, judge) come from the hand labels, never guessed; record the
  numbers in `PLAN.md`.
- Client rules for the local endpoint (thinking off, `--parallel` 4, the cache rather than the
  seed for reproducibility) are in `PLAN.md` P0; the serving script is in `inference`.

## Working rules

- **A branch delivers what it is for, nothing else.** One purpose per branch (one `PLAN.md`
  phase or issue; short name, like `model-choice`) and one PR. Larger work is a feature branch:
  each piece is a branch whose PR targets it under every condition below, and the feature branch
  reaches `main` through one PR. The branch finishes everything its phase or issue asks. A defect
  in what the branch touches is fixed here; one elsewhere gets an issue and its own branch.
- **Everything is tested before a merge**: the full local checks (see Checks) and tests for every
  behaviour the change adds or alters, and CI green. Only then may an agent merge its PR, and only through the PR
  (`gh pr merge <n> --merge --delete-branch --match-head-commit <sha>`), when an independent
  review ran and every defect it found is fixed in the branch, a security read of the diff has
  nothing open, and the head being merged is the commit all of that ran on. Merge `main` in once
  before those final checks and review, or for a conflict. What could not be tested is said in
  the PR and waits for the owner. Never auto-merge (`--auto`) or `--admin`, never push to
  `main`, never tag or release: hand the owner the command. P4 (the nightly cluster job) is a
  deploy: prepare it; it ships as a release only when the owner asks, which is why the settings
  put `kubectl apply` and `docker push` in `ask` (each needs the owner's yes), not in `allow`.
- **Reviews are text, commits are changes.** Findings and the reason for each fix go in the
  review on the PR, never a commit per finding or round: everything found before the commit
  exists goes into it; after that, a new finding is one more review entry and one more commit for
  all of it. Every defect, security point or missing test in what the branch touches is fixed
  before the push, blocking or not; nits (wording, naming, style) are dropped, at most a line in
  the PR; only work outside the branch, or a choice for the owner, becomes an issue (never a
  follow-up of a follow-up).
- Commit messages and PR titles are plain sentences, optionally an area first
  (`plan: gpt-oss-20b generates, Gemma 4 26B judges`). No conventional-commit prefixes, no
  emoji, no AI attribution anywhere (no `Co-Authored-By` or "Generated with" in commits, PR
  text or docs). Commits carry their author's own
  GitHub no-reply address: check `git config user.email` first.
- **Public repository.** CI runs on GitHub's standard runners only, never on a self-hosted one: a
  pull request can come from anyone. No machine paths, personal addresses, client names or names
  of private repositories in files, commits, issues or pull requests. The owner checks
  that with `scripts/scrub-check.sh` and a private word list before a push of their own and before
  a merge; a contributor does not need the list, only the checks above.
- Secrets (`.env`, API keys for a hosted endpoint) are never read, printed or committed.
- Small diffs: don't restyle what you didn't change. Not sure? Ask, with one proposal.
- **Changelog and releases.** `CHANGELOG.md` follows Keep a Changelog. A change users get has its
  line under `## [Unreleased]`, added in one Markdown-only changelog PR after the code PRs merge
  (one per batch; CI-, test- and internal-docs-only changes skip it). A release, only when the owner
  asks, is a prep PR that moves those lines under `## [X.Y.Z] - YYYY-MM-DD`, leaves Unreleased
  empty, updates the compare links and every place naming the version, and says "Part of #N", never
  a closing keyword; after it merges with the local checks passing, the owner tags `vX.Y.Z` on that
  merge commit and the GitHub release notes are that section.
