#!/usr/bin/env bash
# Pre-train the prior (stage B, the base model) as B22 was trained: each size configuration gets its own
# learning rate by a range test, is trained on the train days and read on the select days; choice.json names
# the chosen run (prior design D261).
#
#   scripts/pretrain.sh <new output dir> [configurations, default: A B C D E]
#
# Then read the chosen base on the val days with scripts/prior_base_test.sh.
set -euo pipefail
[ $# -ge 1 ] || { sed -n '2,/^set /p' "$0" | sed '$d'; exit 2; }
OUT=$(realpath -m "$1"); shift
CONFIGURATIONS=("${@:-A B C D E}")
source "$(dirname "$0")/lib/defaults.sh"

log "prior_holdout, configurations ${CONFIGURATIONS[*]}"
python learning/run_ts.py prior_holdout --instructions "$ARTEFACT" --executor "$EXECUTOR" --row-interval-s 4 \
  --configurations ${CONFIGURATIONS[*]} --device cuda --out "$OUT"
log "done: $OUT (the chosen run: $OUT/choice.json)"
