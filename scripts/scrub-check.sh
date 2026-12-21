#!/usr/bin/env bash
# Fails if a word of a private list is anywhere in what a push of this branch would publish: every
# commit (message and identities), every version of every file, every path and link target. The text
# and names of the tracked files as they are now are searched too, as an early warning. The list is UTF-8, one word or name per line, matched whole and without regard to
# case; blank lines and lines that start with # are skipped. Names given after the list are public
# and allowed:
#   scripts/scrub-check.sh <word list> [allowed name]...
# Only a search that ran and found nothing passes (0); a listed word is 1, anything else is 2.
set -uo pipefail
fail() { echo "scrub-check: $1" >&2; exit 2; }
list=${1:?usage: scrub-check.sh <word list> [allowed name]...}
shift
tmp=$(mktemp -d) || fail "no temporary folder"
trap 'rm -rf "$tmp"' EXIT

# Read before the change of folder: a relative path is the caller's.
sed -e $'1s/^\xef\xbb\xbf//' -e 's/\r$//' -- "$list" > "$tmp/list" || fail "cannot read the list"
: > "$tmp/patterns" || fail "cannot write the patterns"
while IFS= read -r word || [ -n "$word" ]; do
  [ -n "${word//[[:space:]]/}" ] && [ "${word:0:1}" != '#' ] || continue
  for name in "$@"; do [ "$word" != "$name" ] || continue 2; done
  printf '%s\n' "$word" >> "$tmp/patterns" || fail "cannot write the patterns"
done < "$tmp/list"
[ -s "$tmp/patterns" ] || fail "the list holds no words"

cd "$(git rev-parse --show-toplevel)" || fail "not in a repository"
[ "$(git rev-parse --is-shallow-repository)" = false ] || fail "a shallow clone does not hold every commit"

# The stored bytes of every object; then messages and identities as UTF-8 and every whole path.
git rev-list --objects HEAD > "$tmp/objects" || fail "cannot list the objects"
cut -d ' ' -f 1 "$tmp/objects" | git cat-file --batch > "$tmp/contents" || fail "cannot read the objects"
git -c core.quotePath=false log --encoding=UTF-8 --root -m --no-renames --name-only \
  --format='%H%n%an <%ae>%n%cn <%ce>%n%B' HEAD > "$tmp/commits" || fail "cannot read the commits"
git -c core.quotePath=false ls-files > "$tmp/names" || fail "cannot list the files"

found=0
# search <what> <git arguments...>
search() {
  local what=$1
  shift
  git "$@"
  case $? in
    0) echo "scrub-check: $what above: a listed word" >&2; found=1 ;;
    1) ;;
    *) fail "the search of $what failed" ;;
  esac
}
search "working tree" grep -a -n -i -w -F -f "$tmp/patterns" -- .
search "history (git log -S finds the commit)" -C "$tmp" grep --no-index -a -h -i -w -F -f patterns -- contents commits names
[ "$found" -eq 0 ] || exit 1
echo "scrub-check: no listed word in $(wc -l < "$tmp/objects" | tr -d ' ') objects of $(git rev-list --count HEAD) commits"
