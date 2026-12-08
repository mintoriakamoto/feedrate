#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
#
# Install this artifact into every agent harness on the machine, once.
#
# The install is a symlink farm, not a copy: each harness's skills directory
# gets a link to skill/feedrate in this checkout, and ~/.local/bin gets
# a link to bin/feedrate.  Because the links point INTO the clone, a single
# `git pull` updates the paper, the numbers and every harness at once.  There is
# no per-harness package to rebuild and no second copy to drift.
#
#   ./install.sh                 install into every detected harness
#   ./install.sh --list          show what would be touched, change nothing
#   ./install.sh --dry-run       same, with actions spelled out
#   ./install.sh --uninstall     remove only links that point into this clone
#   ./install.sh --root DIR      add a harness skills directory (repeatable)
#   ./install.sh --force         replace a stale real directory with a link
#   ./install.sh --no-path       skip the ~/.local/bin/feedrate shim
#
# No sudo, no network, no writes outside the roots listed by --list.
set -euo pipefail

REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
SKILL_SOURCE="$REPO/skill/feedrate"
BIN_SOURCE="$REPO/bin/feedrate"
BIN_LINK="${HOME}/.local/bin/feedrate"
MARKER="name: feedrate"

DRY_RUN=0
UNINSTALL=0
FORCE=0
WITH_PATH=1
LIST_ONLY=0
EXTRA_ROOTS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --list) LIST_ONLY=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --uninstall) UNINSTALL=1 ;;
    --force) FORCE=1 ;;
    --no-path) WITH_PATH=0 ;;
    --root) EXTRA_ROOTS+=("${2:?--root needs a directory}"); shift ;;
    -h|--help) sed -n '3,26p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

# Detected harness roots.  Each is a directory that already holds one
# directory per skill.  Anything not present is reported, not created.
KNOWNS=(
  "${HOME}/.agents/skills"
  "${HOME}/.claude/skills"
  "${HOME}/.config/opencode/skills"
  "${HOME}/.hermes/skills"
  "${HOME}/.pi/skills"
)

roots=()
for candidate in "${KNOWNS[@]}"; do
  [ -d "$candidate" ] && roots+=("$candidate")
done
if [ -n "${FEEDRATE_SKILL_ROOTS:-}" ]; then
  IFS=':' read -r -a env_roots <<< "$FEEDRATE_SKILL_ROOTS"
  for candidate in "${env_roots[@]}"; do
    [ -n "$candidate" ] && [ -d "$candidate" ] && roots+=("$candidate")
  done
fi
for candidate in ${EXTRA_ROOTS[@]+"${EXTRA_ROOTS[@]}"}; do
  [ -d "$candidate" ] || { echo "root does not exist: $candidate" >&2; exit 2; }
  roots+=("$candidate")
done

# Deduplicate while keeping order.
unique_roots=()
for root in ${roots[@]+"${roots[@]}"}; do
  seen=0
  for existing in ${unique_roots[@]+"${unique_roots[@]}"}; do
    [ "$existing" = "$root" ] && seen=1
  done
  [ "$seen" -eq 0 ] && unique_roots+=("$root")
done
roots=(${unique_roots[@]+"${unique_roots[@]}"})

if [ "${#roots[@]}" -eq 0 ]; then
  echo "no harness skills directory detected." >&2
  echo "create one, or pass --root DIR (e.g. --root ~/.config/myharness/skills)" >&2
  exit 3
fi

is_ours() {   # is_ours <path> -- a real file or link that belongs to this artifact
  local path=$1
  [ -f "$path/SKILL.md" ] && grep -q "^$MARKER$" "$path/SKILL.md" 2>/dev/null
}

link_state() {  # link_state <link> <expected>
  local link=$1 expected=$2
  if [ -L "$link" ]; then
    local target; target=$(readlink -f "$link" 2>/dev/null || true)
    if [ "$target" = "$expected" ]; then echo linked; else echo stale; fi
  elif [ -e "$link" ]; then
    echo conflict
  else
    echo absent
  fi
}

act() {  # act <description> <command...>
  if [ "$LIST_ONLY" -eq 1 ]; then
    echo "  would: $1"
  elif [ "$DRY_RUN" -eq 1 ]; then
    echo "  would: $1"
  else
    shift
    "$@"
  fi
}

remove_link() {  # remove_link <path> <expected-root>
  local path=$1 expected=$2
  [ -L "$path" ] || return 0
  local target; target=$(readlink -f "$path" 2>/dev/null || true)
  case "$target" in
    "$expected"|"$expected"/*) rm -f "$path"; echo "  removed $path" ;;
  esac
}

if [ "$UNINSTALL" -eq 1 ]; then
  echo "uninstalling from ${#roots[@]} harness root(s)"
  for root in "${roots[@]}"; do
    remove_link "$root/feedrate" "$SKILL_SOURCE"
  done
  remove_link "$BIN_LINK" "$BIN_SOURCE"
  echo "done. links that pointed elsewhere were left alone."
  exit 0
fi

echo "checkout: $REPO"
echo "harness roots: ${#roots[@]}"
echo
printf '%-46s %-10s %s\n' "HARNESS ROOT" "STATE" "ACTION"
refused=0
for root in "${roots[@]}"; do
  target="$root/feedrate"
  state=$(link_state "$target" "$SKILL_SOURCE")
  case "$state" in
    linked)  printf '%-46s %-10s %s\n' "$root" "$state" "ok" ;;
    absent)  printf '%-46s %-10s %s\n' "$root" "$state" "link"
             act "ln -s $SKILL_SOURCE $target" ln -s "$SKILL_SOURCE" "$target" ;;
    stale)   printf '%-46s %-10s %s\n' "$root" "$state" "relink"
             act "relink $target" ln -sfn "$SKILL_SOURCE" "$target" ;;
    conflict)
      if is_ours "$target" || [ "$FORCE" -eq 1 ]; then
        printf '%-46s %-10s %s\n' "$root" "$state" "replace with link"
        act "replace $target" bash -c 'rm -rf "$1" && ln -s "$2" "$1"' _ "$target" "$SKILL_SOURCE"
      else
        printf '%-46s %-10s %s\n' "$root" "$state" "REFUSED (a real directory is there; --force to replace)"
        refused=$((refused+1))
      fi ;;
  esac
done

if [ "$WITH_PATH" -eq 1 ]; then
  echo
  state=$(link_state "$BIN_LINK" "$BIN_SOURCE")
  printf '%-46s %-10s %s\n' "$BIN_LINK" "$state" \
    "$([ "$state" = linked ] && echo ok || echo link)"
  case "$state" in
    absent)  act "ln -s $BIN_SOURCE $BIN_LINK" bash -c 'mkdir -p "$(dirname "$1")" && ln -s "$2" "$1"' _ "$BIN_LINK" "$BIN_SOURCE" ;;
    stale)   act "relink $BIN_LINK" bash -c 'ln -sfn "$2" "$1"' _ "$BIN_LINK" "$BIN_SOURCE" ;;
    conflict) echo "  REFUSED: something that is not a link is at $BIN_LINK"; refused=$((refused+1)) ;;
  esac
  case ":$PATH:" in
    *":${HOME}/.local/bin:"*) ;;
    *) [ "$LIST_ONLY" -eq 0 ] && echo "note: ${HOME}/.local/bin is not on PATH; add it to use the feedrate shim" ;;
  esac
fi

[ "$LIST_ONLY" -eq 1 ] && { echo; echo "list mode: nothing was written."; exit 0; }
[ "$DRY_RUN" -eq 1 ] && { echo; echo "dry run: nothing was written."; exit 0; }

echo
echo "verifying the checkout"
python3 -m unittest discover -s "$REPO/tests" >/dev/null 2>&1 \
  && echo "  contract tests: PASS" \
  || { echo "  contract tests: FAIL (run: cd $REPO && make test)" >&2; exit 1; }
chmod +x "$BIN_SOURCE" "$REPO/install.sh"
echo "  entry point: $(python3 "$BIN_SOURCE" where)"
echo
if [ "$refused" -gt 0 ]; then
  echo "NOT INSTALLED EVERYWHERE: $refused target(s) refused; nothing was overwritten." >&2
  echo "resolve the REFUSED rows above, or re-run with --force." >&2
  exit 3
fi
echo "installed. every harness now reads $REPO/skill/feedrate."
echo "later, one 'git -C $REPO pull' updates all of them at once."
