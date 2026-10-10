# datagen

Synthetic data for evals and test fixtures, generated with a local model: question/answer sets
for retrieval evals, agent tasks for `hrn-evals`, and structured records (invoices, job postings)
for application tests. **Nothing is built yet:** the repository is a plan.

`PLAN.md` is the work queue and holds every decision with its reason (language, model, storage,
filters, contracts). A session reads it first, takes the first unchecked phase whose
prerequisites are done, delivers it as one PR, and ticks that phase in `PLAN.md` in the same PR.
Don't re-argue a decision recorded there; if new measurements change one, change the table row
and its reason.

| Path | Holds |
|---|---|
| `PLAN.md` | Work queue (phases P0-P4), boundaries, contracts, filters, decisions. |
| `README.md` | What the repository is for, in a paragraph. |
| `out/`, `.cache/` | Ignored: generated datasets and the model-call cache (planned, see `PLAN.md`). |

## Checks

None yet: there is no code and no CI. The PR that adds the Go module (P1) also adds a workflow on
`vars.CI_RUNNER` running `go vet ./...` and `go test ./...`, a `.claude/skills/check/SKILL.md`
that runs the same, and a Checks section here listing them.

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
  (the cache makes reruns cheap). Hand-edits break reproducibility and the manifest. The
  exception is the hand-labelled calibration set (P0/P2), which is written by hand on purpose.
- Generated output goes to `out/` (ignored) unless a phase says to commit it. Model files
  (`*.gguf`) are never committed.
- Thresholds (grounding, dedup, judge) come from the hand labels, never guessed; record the
  numbers in `PLAN.md`.
- Client rules for the local endpoint (thinking off, `--parallel` 4, the cache rather than the
  seed for reproducibility) are in `PLAN.md` P0; the serving script is in `inference`.

## Working rules

- One branch per change (short name, like `model-choice`), one PR. **Everything is tested before
  a merge**: the full local checks (`/check`, once P1 adds it), tests for every behaviour the
  change adds or alters, and CI green on the owner's runner (once there is CI). Only then may an
  agent merge its PR, and only through the PR (`gh pr merge <n> --merge --delete-branch
  --match-head-commit <sha>`), when an independent review ran and its findings are fixed, a
  security read of the diff has nothing open, and the head being merged is the commit all of
  that ran on. What could not be tested is said in the PR and waits for the owner. Never
  auto-merge (`--auto`) or `--admin`, never push to `main`, never tag, release or deploy: hand
  the owner the command. P4 (the nightly cluster job) is a deploy: prepare it, the owner applies it.
- Commit messages and PR titles are plain sentences, optionally an area first
  (`plan: gpt-oss-20b generates, Gemma 4 26B judges`). No conventional-commit prefixes, no
  emoji, no AI attribution lines.
- Private repository: CI spends no GitHub Actions minutes. Linux jobs run on `vars.CI_RUNNER`,
  Windows on `vars.CI_RUNNER_WINDOWS`; never add a hosted-runner fallback.
- Secrets (`.env`, API keys for a hosted endpoint) are never read, printed or committed.
- Small diffs: don't restyle what you didn't change. Not sure? Ask, with one proposal.
