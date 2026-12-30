#!/usr/bin/env bash
# Read one trained position-only baseline (PatchTST, iTransformer or MAIFormer) on the val days:
#   - single aircraft: the 1000 flights of the base model's readout (200 of each airport);
#   - multi-aircraft: the 1500 real and the 1500 augmented windows of the fixed set, each judged by the window judge.
# With --test, the same on the test days (once a model: a second test read of a model is refused).
#
#   scripts/baseline_test.sh <checkpoint.pt> <new output dir> [--test]
#
# Writes <out>/single (rollout, records, summary) and <out>/<list> (window tracks) with <out>/<list>/judged.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,/^set /p' "$0" | sed '$d'; exit 2; }
CHECKPOINT=$(realpath "$1"); OUT=$(realpath -m "$2")
source "$(dirname "$0")/lib/defaults.sh"
defaults_split "${3:-}"

log "single aircraft, $SPLIT days"
python learning/run_ts.py baseline_evaluate --checkpoint "$CHECKPOINT" --like "$SINGLE" --out "$OUT/single" --device cuda
for LIST in real augmented; do
  log "multi-aircraft, $SPLIT days, $LIST list"
  ./py -m evaluation.windows --checkpoint "$CHECKPOINT" --windows "$WINDOWS" --list $LIST "${TEST_FLAG[@]}" \
    --executor "$EXECUTOR" --out "$OUT/$LIST" --device cuda
  ./py -m evaluation.windows.judged --tracks "$OUT/$LIST"
done
log "done: $OUT"
