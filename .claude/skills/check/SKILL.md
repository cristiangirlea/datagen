---
name: check
description: Run what CI runs (gofmt, go vet, go build, go test) and report the result; use before a push, a review or a merge.
---

# check

Run the commands of `.github/workflows/ci.yml` from the repository root, in this order, and
stop at the first one that fails. Run a block whole, as one command: each line ends the block
with a failing status when its command fails, a `gofmt` that cannot run included. The tests use
a fake model server on loopback: no GPU, no model and no network are needed.

Git Bash:

```bash
unformatted="$(gofmt -l .)" || { echo "gofmt failed"; exit 1; }
[ -z "$unformatted" ] || { echo "not formatted with gofmt:"; echo "$unformatted"; exit 1; }
go vet ./... || exit 1
go build ./... || exit 1
go test -count=1 ./... || exit 1
```

PowerShell:

```powershell
$ErrorActionPreference = 'Stop'
$unformatted = gofmt -l .
if ($LASTEXITCODE) { "gofmt failed"; exit 1 }
if ($unformatted) { "not formatted with gofmt:"; $unformatted; exit 1 }
go vet ./...;            if ($LASTEXITCODE) { exit 1 }
go build ./...;          if ($LASTEXITCODE) { exit 1 }
go test -count=1 ./...;  if ($LASTEXITCODE) { exit 1 }
```

Report each command with its result, and for a failure the output that shows why. Fix a
formatting failure with `gofmt -w <file>` on the files listed, nothing wider.

CI skips a change that touches only top-level `*.md` or `docs/**.md`. For such a change, and
for `.claude/settings.json`, also run `git diff --check origin/main...HEAD` and parse the
settings file (`node -e "JSON.parse(require('fs').readFileSync('.claude/settings.json','utf8'))"`).

The owner, and an agent working for the owner, also runs the scrub check in Git Bash before a push
or a merge. The word list is private and stays outside this repository: `SCRUB_WORDS` holds its
path, and the names after it are public repositories. A contributor skips it.

```bash
scripts/scrub-check.sh "${SCRUB_WORDS:?set it to the private word list}" datagen harness hrn-evals inference
```

If `SCRUB_WORDS` is not set, say that the scrub check was not run.

`go test -race` needs a C compiler; where there is none, say so instead of reporting it as run.
