#!/usr/bin/env bash
# Read a pre-trained base model on single aircraft: free generation on 1000 flights of the val days
# (200 of each airport, one sample a flight, seed 1337). The base model's val read is made once
# (a second val read of the same model is refused).
# With --test, the same on the test days (once a model).
#
#   scripts/prior_base_test.sh <prior run dir, e.g. <pretrain out>/A/s1337> <new output dir> [--test]
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,/^set /p' "$0" | sed '$d'; exit 2; }
PRIOR=$(realpath "$1") OUT=$(realpath -m "$2")
source "$(dirname "$0")/lib/defaults.sh"
defaults_split "${3:-}"
INSTRUCTIONS=$ARTEFACT
[ "$SPLIT" = test ] && INSTRUCTIONS=$TEST_ARTEFACT

log "prior_free_generation, $SPLIT days"
python learning/run_ts.py prior_free_generation --prior "$PRIOR" --instructions "$INSTRUCTIONS" --executor "$EXECUTOR" \
  --split "$SPLIT" --per-airport 200 --samples 1 --seed 1337 --chunk 400 --device cuda --out "$OUT"
log "done: $OUT"
