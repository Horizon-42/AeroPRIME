#!/usr/bin/env bash
# Read a post-trained (final) model, a chosen round of a stage D campaign, on multi-aircraft traffic: the
# 1500 real and the 1500 augmented windows of the fixed set of the val days, each flown as stage D's
# readout flies a window, under the campaign's own procedure rules.
# With --test, the same on the test days (once a model and list).
#
#   scripts/prior_final_test.sh <stage D campaign dir> <round> <new output dir> [--test]
#
# Writes <out>/<list>: config.json, windows.jsonl, readout.json.
set -euo pipefail
[ $# -ge 3 ] || { sed -n '2,/^set /p' "$0" | sed '$d'; exit 2; }
CAMPAIGN=$(realpath "$1") ROUND=$2 OUT=$(realpath -m "$3")
source "$(dirname "$0")/lib/defaults.sh"
defaults_split "${4:-}"
export OMP_NUM_THREADS=1

for LIST in real augmented; do
  log "round $ROUND, $SPLIT days, $LIST list"
  python learning/run_ts.py campaign_test --campaign "$CAMPAIGN" --round "$ROUND" --windows "$WINDOWS" --list $LIST \
    "${TEST_FLAG[@]}" --out "$OUT/$LIST" "${SPEAK[@]}"
done
log "done: $OUT"
