#!/usr/bin/env bash
# Resume an optimizer read of a fixed list, detached (it survives the terminal). A stopped read is resumed by the SAME
# command (`./py -m optimization.traffic_optimization read`, with --test when the list is of the test days): the windows already flown are kept, the rest are flown. This
# script reads that command from the read's own config.json, so a resume cannot drift from the start.
#
#   scripts/optimizer_read_resume.sh [<read dir>]      # default: the re-run's read of the real list (2026-11-16)
#   scripts/optimizer_read_status.sh [<read dir>]      # then watch it
#
# The re-run of 2026-11-16 runs as a chain (single read, then real, then augmented, each judged): resume the whole
# chain by its unit's command, written at the top of its chain.sh; this script resumes one multi-aircraft read alone.
#
# Refused: a read still running; an uncommitted tree (the runner refuses it too); a HEAD whose optimizer or simulation
# code differs from the commit the read started at (the flown and the unflown windows would be flown by different code).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/outputs/optimization/POOLED/test_windows_it1000_20261116/real}"
OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
cd "$ROOT"

if ps -eo args | grep -E "[t]raffic_optimization(\.py)? read" | grep -qF -- "$(realpath --relative-to="$ROOT" "$OUT")"; then
  echo "the read in $OUT is running; watch it: scripts/optimizer_read_status.sh $OUT" >&2; exit 1
fi
if [ -n "$(git status --porcelain)" ]; then
  echo "the tree has uncommitted changes; a read is run from a commit:" >&2; git status --short >&2; exit 1
fi
CONFIG="$OUT/config.json"
[ -f "$CONFIG" ] || { echo "$CONFIG is missing: start a new read with ./py -m optimization.traffic_optimization read" >&2; exit 1; }
read -r WINDOWS LIST RECIPE JOBS STARTED TEST < <(python3 - "$CONFIG" <<'EOF'
import json, os, sys
c = json.load(open(sys.argv[1]))
split = json.load(open(c["windows"]))["split"]                          # the list's days decide --test
print(os.path.dirname(c["windows"]), c["list"], c["recipe"], c["jobs"], c["git"]["head"], "--test" if split == "test" else "")
EOF
)
CHANGED="$(git diff --name-only "$STARTED" HEAD -- optimization simulation)"
if [ -n "$CHANGED" ]; then
  echo "the optimizer or simulation code changed since the read started at ${STARTED:0:7}:" >&2
  echo "$CHANGED" >&2; exit 1
fi

source scripts/lib/activate_env.sh
aeroviz_activate_env
echo "== $(date -u +%FT%TZ) resume at $(git rev-parse --short HEAD) (started at ${STARTED:0:7})" >> "$OUT.log"
setsid nohup ./py -m optimization.traffic_optimization read $TEST --windows "$WINDOWS" --list "$LIST" --recipe "$RECIPE" \
  --out "$OUT" --jobs "$JOBS" >> "$OUT.log" 2>&1 < /dev/null &
disown
sleep 5
tail -n 3 "$OUT.log"
echo "running (pid $!); watch it: scripts/optimizer_read_status.sh $OUT"
