# The nightly run: design and dry run

The design for P4 of [PLAN.md](../PLAN.md). **Nothing in this repository schedules it**: the nightly
job, scheduled on 2027-01-02, and its recipe belong to the maintainer's own cluster.
The local wrapper is `datagen nightly <recipe.json> --root <existing-dir> --date YYYY-MM-DD [--parallel N]`.
It uses `datagen run` generation and `datagen diff` verification without changing the recipe seed.
The command calls the configured trusted local model unless replies are already cached.
Only the synthetic test dry run is offline; it uses a fake loopback model, not real inference.

## One night

Each night has a directory of its own, named by the date the schedule meant:

```
<root>/<recipe name>/2026-01-14/
  dataset/     data.jsonl, rejects.jsonl, manifest.json
  cache/       this night's model replies
  diff.json    against the previous night
```

1. Take the night's date from the scheduled time, not from the clock: a retry after midnight must
   go on with the same directory.
2. The previous night is the latest earlier date that has a `dataset/manifest.json`. A night that
   failed before publishing the manifest has none and is passed over. The manifest is published
   first; a manifest-present but incomplete dataset must fail verification and be resumed in its
   own nightly directory, never skipped. Before generating or creating the current night,
   verify that previous dataset: its name, kind and seed must match, and it must be an
   unjudged, unbridged and unredacted generation. A mismatch or corruption leaves the current
   night unpublished.
3. `datagen run <recipe> -o <night>/dataset --cache <night>/cache --parallel 4`. On a retry this
   picks up where it stopped, or verifies the dataset that is there. If there is no previous
   night, verify the current dataset and stop here with success unless an unexplained report exists.
4. On retry, if `<night>/diff.json` exists, recompute the expected report from the same two
   verified dataset directories and compare bytes. Stop with success only when they match;
   otherwise fail without overwriting. A hard-link publication makes the file whole, not trustworthy.
5. `datagen diff <previous>/dataset <night>/dataset -o <night>/diff.json`.

If `diff` refuses the previous night, the job fails. It must not fall back to an older night: a
dataset that changed after it was written is what the check is there to find.

A difference is not a failure (`diff` exits 0). Whether some difference should raise an alert is
left open until there are real reports to look at.

## Decisions

Settled with the scheduled job on 2027-01-02.

- **A cache for each night.** With one shared cache, a second night of the same recipe
  makes no model call and writes the same bytes. `identical: true` would then show that the plumbing
  works and say nothing about the model. The seed alone does not reproduce replies under
  concurrency (PLAN.md, P0), so with a fresh cache some `changed` records are expected even when
  nothing else changed.
- **The recipe stays the same between nights.** The local wrapper
  refuses a changed seed, since changing it would make nearly every record `changed` and the
  counts say little. Recipe changes with a stable name and seed remain comparable.
- **Every night is kept.** The scheduled recipe's take about 120 KB each. Should nights ever be deleted,
  the latest whole one must stay.

## Limits to respect

- The model stays on the Windows host. The wrapper accepts only literal loopback addresses,
  `localhost` and `host.k3d.internal`. That last name does not resolve in every k3d cluster, and a
  model server that checks the `Host` header refuses it, so the scheduled job calls `127.0.0.1` and a
  forwarder in the pod passes the calls on to the host. These names rely on trusted
  local DNS/network configuration; the allowlist is not a network sandbox and cannot prove a
  server will not forward requests. The model client sends no credentials, uses no proxy and
  follows no redirects. A cluster deployment still requires owner verification of endpoint and
  egress. The address is part of the recipe hash and cache key, so a dataset made through
  `127.0.0.1` differs from the cluster recipe in `recipe.sha256` and `endpoint`.
- The bridge takes plain `http` only on a loopback address. A nightly recipe has no `bridge` member
  until the bridge is reachable from the cluster over `https`.
- **Redaction is not supported.** Nothing in this version redacts, so a night must never look as if
  it had been. Neither the recipe nor the manifest has a member to configure or record it. These
  are refused, before any model call and before the night's directory is made:
  - a recipe with a `redaction` member (or `redact`, or any other unknown name), at the top level
    or inside another typed member such as `bridge`: the parser refuses every field it does not
    know, whatever its value;
  - a previous night whose manifest has a `redaction` member: the manifest reader refuses unknown
    members in the same way;
  - a previous night whose manifest does not list exactly the filters that generation of this kind
    runs here, in their order: one missing, repeated, moved or added, such as a filter named
    `redact`. A filter's name is a value, not a member, so the wrapper checks it itself.

  The names inside a recipe's `schema` are data, not configuration: a record may have a property
  called `redaction` or `redact`. It is generated like any other, and nothing is redacted.

  Supporting redaction later means changing these checks on purpose.
- The volume must support hard links, for the dataset, the cache and `diff.json`.
- One run at a time (`concurrencyPolicy: Forbid`, and a lock on the volume for jobs started by hand),
  as the model server has four slots.
  The local command accepts 1–4 workers but does not schedule or lock concurrent invocations.
  Use an existing caller-controlled root; directory aliases in the dated tree are refused.
  Do not concurrently rename or replace directory trees or change the recipe during a run.
- A nightly recipe must not use a bridge yet. A previous dataset with a changed recipe
  name, kind or seed is refused before generation; changed recipe contents with the same
  name, kind and seed can be compared.
- `diff` needs no network, token or model.

## The dry run

It rehearses the steps above without real inference, a cluster or live data. Use two made-up `record` recipes
of the same name, and fill their datasets with the fake model server of the tests.

| Step | Expected |
| --- | --- |
| Night 1, nothing before it | Dataset written, no `diff.json`, success. |
| Night 2, one record more in the recipe | `diff.json` with `added: 1` and `recipe.sha256` under `recipe_differs`. |
| Night 2 again | No model call with its intact cache, all files as they were, success. |
| `data.jsonl` of night 1 edited, night 3 | The job fails naming the old dataset before generating night 3; no current manifest or report. |
| `data.jsonl` of night 1 removed, night 1 as the previous one | The job fails: the dataset is incomplete. |
| Run stopped before the manifest is published, next night | The stopped night is passed over. |
| Run stopped after the manifest but before both files are published | Next night fails; resume the partial night to finish publication, then retry. |
| Existing report on retry is invalid or differs from recomputed bytes | Retry fails and leaves it unchanged. |
| Cleanup fails after the report is linked | A retry verifies the committed report byte-for-byte; never overwrites it. |
| A recipe with a `redaction` member | The job fails naming the field; nothing is created and no model call is made. |
| Night 1's manifest with a `redaction` member or a filter named `redact`, night 2 | The job fails naming night 1; no night 2 directory and no model call. |

For the edited-file step, make night 1 the previous one of night 3 by leaving night 2 out.

`TestDiffOfTwoRuns` covers the comparison of the first two rows, and `TestDiffRefusals` the refusals.
`TestNightlyDryRun` exercises the wrapper against a synthetic loopback model: independent
per-night caches, first-night behavior, previous date selection, exact retry, corrupt report,
partial publication and recovery, and a corrupt latest earlier night.
`TestNightlyRefusesARedactionRecipeBeforeAnyEffect` and
`TestNightlyRefusesARedactedManifestBeforeGeneration` cover the last two rows, and
`TestNightlyAllowsSchemaPropertiesNamedRedaction` the schema names that are allowed. These
tests start no schedule.

## What closes P4

All of this, observed and recorded in PLAN.md:

- two runs started by the schedule on two nights, not by hand, against the real model;
- both datasets whole, and the second night's `diff.json` naming their two manifest hashes;
- someone other than the job repeating `datagen diff` on the two directories and getting the same
  bytes.

A dry run, a test or two runs started by hand do not close it.
